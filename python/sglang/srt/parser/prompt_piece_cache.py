"""Encode only the pieces of a rendered prompt that were not encoded before.

An agent sends its whole conversation again on every turn. deepseek-recipe encodes
all of it each time, on one thread when the model is multimodal: about a second at
750K tokens, during which the server passes on no other request's tokens.

A rendered prompt names the ranges that hold its control tokens. The text between
two of them is encoded on its own, without the tokenizer's added tokens, so its ids
depend on that text alone and can be kept. The served tokenizer would read a control
token spelled inside a message as the token, and with `encode_special_tokens` still
does so for the added tokens not marked special. Hence the copy of the tokenizer
without added tokens.

The table holds, for each piece of text, a keyed digest and its ids: never text. The
key is drawn at start and the table ends with the process. SGLANG_PROMPT_PIECE_CACHE_MB
bounds its memory; the pieces used longest ago leave first.

A wrong id is a silently wrong prompt, so the ids are compared with the whole
encoding twice: at start, on conversations full of spelled-out control tokens, where a
difference refuses the cache; and on SGLANG_PROMPT_PIECE_CACHE_VERIFY of the requests,
the first one after the server is up included, where a difference serves the whole
encoding, is counted, empties the table and turns the cache off until the server
restarts.

SGLANG_PROMPT_PIECE_CACHE turns it on. `/set_internal_state` can pause it, resume it
and set the checked share (`prompt_piece_cache`, `prompt_piece_cache_verify`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from array import array
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional, Sequence

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

logger = logging.getLogger(__name__)

ENABLE_KEY = "prompt_piece_cache"
VERIFY_KEY = "prompt_piece_cache_verify"
CONTROL_KEYS = frozenset((ENABLE_KEY, VERIFY_KEY))

_DIGEST_BYTES = 16
_ID_BYTES = array("i").itemsize
# What an entry takes beside its ids: two bytes objects and an OrderedDict slot,
# counted while the dict is at its emptiest.
_ENTRY_OVERHEAD_BYTES = 360
# Text handed to the tokenizer in one call, which holds the encodings of all of it.
_BATCH_CHARS = 1 << 18


class PieceTable:
    """Ids by piece digest, at most `max_bytes` of them, least recently used out."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.num_bytes = 0
        self._ids: OrderedDict[bytes, bytes] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._ids)

    def lookup(self, digests: Iterable[bytes]) -> dict[bytes, bytes]:
        found = {}
        with self._lock:
            for digest in digests:
                ids = self._ids.get(digest)
                if ids is not None:
                    self._ids.move_to_end(digest)
                    found[digest] = ids
        return found

    def add(self, pieces: Mapping[bytes, bytes]) -> None:
        with self._lock:
            for digest, ids in pieces.items():
                if digest not in self._ids:
                    self._ids[digest] = ids
                    self.num_bytes += len(ids) + _ENTRY_OVERHEAD_BYTES
            while self.num_bytes > self.max_bytes:
                _, ids = self._ids.popitem(last=False)
                self.num_bytes -= len(ids) + _ENTRY_OVERHEAD_BYTES

    def clear(self) -> None:
        with self._lock:
            self._ids.clear()
            self.num_bytes = 0


class _Metrics:
    def __init__(self):
        # prometheus_client picks its value backend on import, after the server
        # has set PROMETHEUS_MULTIPROC_DIR.
        from prometheus_client import Counter, Gauge

        requests = Counter(
            name="sglang:prompt_piece_cache_requests_total",
            documentation="Prompts the piece cache encoded, by what became of them: "
            "served; verified (equal to the whole encoding, served); mismatch or "
            "failed (the whole encoding was served).",
            labelnames=["result"],
        )
        self.requests = {
            result: requests.labels(result=result)
            for result in ("served", "verified", "mismatch", "failed")
        }
        tokens = Counter(
            name="sglang:prompt_piece_cache_tokens_total",
            documentation="Prompt tokens by whether the piece cache held them (kept) "
            "or encoded them (encoded).",
            labelnames=["source"],
        )
        self.tokens = {
            source: tokens.labels(source=source) for source in ("kept", "encoded")
        }
        self.table_bytes = Gauge(
            name="sglang:prompt_piece_cache_bytes",
            documentation="Memory the piece cache's table takes.",
            multiprocess_mode="livesum",
        )
        self.active = Gauge(
            name="sglang:prompt_piece_cache_active",
            documentation="Whether prompts go through the piece cache.",
            multiprocess_mode="livemin",
        )


_metrics: Optional[_Metrics] = None


def _metrics_or_none() -> Optional[_Metrics]:
    global _metrics
    if _metrics is None:
        from sglang.srt.runtime_context import get_context, get_observability

        # Unpublished where prompts are rendered without a server.
        published = get_context().is_config_namespace_published("observability")
        if published and get_observability().enable_metrics:
            with _encoders_lock:
                _metrics = _metrics or _Metrics()
    return _metrics


class PromptPieceEncoder:
    """The ids of rendered prompts, for one tokenizer. `encode_whole`, where a
    method takes it, gives the ids the server has without this cache."""

    def __init__(self, tokenizer: Any, *, max_bytes: int, verify_share: float = 0.0):
        from tokenizers import Tokenizer

        config = json.loads(tokenizer.to_str())
        if config.get("truncation") or config.get("padding"):
            raise ValueError("the tokenizer truncates or pads")
        self.added_tokens = [token["content"] for token in config["added_tokens"]]
        config["added_tokens"] = []
        self._text_tokenizer = Tokenizer.from_str(json.dumps(config))
        self._token_to_id = tokenizer.token_to_id
        self._special_ids: dict[str, bytes] = {}
        self._key = os.urandom(32)
        self.table = PieceTable(max_bytes)
        self.enabled = True
        self.distrusted = False
        self.verify_share = verify_share
        self._lock = threading.Lock()
        self.compare_next()
        self.results = dict.fromkeys(("served", "verified", "mismatch", "failed"), 0)
        self._failures_logged: set[str] = set()

    def prompt_ids(
        self,
        prompt: str,
        special_ranges: Sequence[tuple[int, int]],
        encode_whole: Callable[[], list[int]],
    ) -> list[int]:
        try:
            ids, num_encoded = self.encode(prompt, special_ranges)
        except Exception as error:  # noqa: BLE001
            self._count("failed")
            self._log_failure(error)
            return encode_whole()
        self._report(kept=len(ids) - num_encoded, encoded=num_encoded)
        if not self._takes_sample():
            self._count("served")
            return ids
        expected = encode_whole()
        if ids == expected:
            self._count("verified")
            return ids
        self._count("mismatch")
        self._distrust(len(ids), len(expected))
        return expected

    def encode(
        self, prompt: str, special_ranges: Sequence[tuple[int, int]]
    ) -> tuple[list[int], int]:
        """The ids of `prompt` and how many of them the table did not hold."""
        # A control token stands as its spelling (str), a text as its digest (bytes).
        layout: list[Any] = []
        texts: dict[bytes, str] = {}
        cursor = 0
        for start, end in special_ranges:
            if start > cursor:
                layout.append(self._digest(prompt[cursor:start], texts))
            layout.append(prompt[start:end])
            cursor = end
        if cursor < len(prompt):
            layout.append(self._digest(prompt[cursor:], texts))

        ids = self.table.lookup(texts)
        missing = {digest: text for digest, text in texts.items() if digest not in ids}
        ids.update(self._encode_texts(missing))
        joined = array("i")
        joined.frombytes(
            b"".join(
                [
                    ids[piece] if type(piece) is bytes else self._special_id(piece)
                    for piece in layout
                ]
            )
        )
        num_encoded = sum(len(ids[digest]) for digest in missing) // _ID_BYTES
        return joined.tolist(), num_encoded

    def _digest(self, text: str, texts: dict[bytes, str]) -> bytes:
        digest = hashlib.blake2b(
            text.encode(), digest_size=_DIGEST_BYTES, key=self._key
        ).digest()
        texts[digest] = text
        return digest

    def _special_id(self, spelling: str) -> bytes:
        token_ids = self._special_ids.get(spelling)
        if token_ids is None:
            token_id = self._token_to_id(spelling)
            if token_id is None:
                raise ValueError("a control token is not in the vocabulary")
            token_ids = self._special_ids[spelling] = array("i", [token_id]).tobytes()
        return token_ids

    def _encode_texts(self, texts: Mapping[bytes, str]) -> dict[bytes, bytes]:
        encoded: dict[bytes, bytes] = {}
        batch: list[bytes] = []
        num_chars = 0
        for position, (digest, text) in enumerate(texts.items(), start=1):
            batch.append(digest)
            num_chars += len(text)
            if num_chars < _BATCH_CHARS and position < len(texts):
                continue
            # The tokenizer releases the GIL, so the event loop runs on.
            encodings = self._text_tokenizer.encode_batch_fast(
                [texts[digest] for digest in batch], add_special_tokens=False
            )
            for digest, encoding in zip(batch, encodings, strict=True):
                encoded[digest] = array("i", encoding.ids).tobytes()
            batch, num_chars = [], 0
        self.table.add(encoded)
        return encoded

    def compare_next(self) -> None:
        """Have the next prompt compared, whatever the share, unless it is 0."""
        with self._lock:
            self._verify_credit = 1.0

    def _takes_sample(self) -> bool:
        with self._lock:
            if self.verify_share <= 0:
                return False
            self._verify_credit += self.verify_share
            if self._verify_credit < 1:
                return False
            self._verify_credit = min(self._verify_credit - 1, 1.0)
            return True

    def _count(self, result: str) -> None:
        with self._lock:
            self.results[result] += 1
        metrics = _metrics_or_none()
        if metrics is not None:
            metrics.requests[result].inc()

    def _report(self, *, kept: int, encoded: int) -> None:
        metrics = _metrics_or_none()
        if metrics is not None:
            metrics.tokens["kept"].inc(kept)
            metrics.tokens["encoded"].inc(encoded)
            metrics.table_bytes.set(self.table.num_bytes)
            metrics.active.set(self.enabled)

    def _log_failure(self, error: Exception) -> None:
        # The type alone: a message may quote the prompt.
        name = type(error).__name__
        if name not in self._failures_logged:
            self._failures_logged.add(name)
            logger.warning(
                "Prompt piece cache: %s; such prompts are encoded whole "
                "(logged once, counted in the metric)",
                name,
            )

    def _distrust(self, num_ids: int, num_expected: int) -> None:
        self.distrusted = True
        self.set_enabled(False)
        self.table.clear()
        metrics = _metrics_or_none()
        if metrics is not None:
            metrics.table_bytes.set(0)
        logger.error(
            "Prompt piece cache: wrong ids for a prompt (%d ids, whole encoding %d). "
            "The whole encoding was served and the cache is off until a restart.",
            num_ids,
            num_expected,
        )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        metrics = _metrics_or_none()
        if metrics is not None:
            metrics.active.set(enabled)


# By tokenizer: the server builds several DeepSeekRecipe objects on one.
_encoders: dict[bytes, Optional[PromptPieceEncoder]] = {}
_encoders_lock = threading.Lock()


def for_recipe(recipe: DeepSeekRecipe) -> Optional[PromptPieceEncoder]:
    """The piece encoder of `recipe`'s tokenizer, shared by all that use it; None
    when it is switched off or fails its check, and prompts are encoded whole."""
    if not envs.SGLANG_PROMPT_PIECE_CACHE.get():
        return None
    share = envs.SGLANG_PROMPT_PIECE_CACHE_VERIFY.get()
    if not 0 <= share <= 1:
        raise ValueError("SGLANG_PROMPT_PIECE_CACHE_VERIFY must be between 0 and 1")
    megabytes = envs.SGLANG_PROMPT_PIECE_CACHE_MB.get()
    if megabytes < 1:
        raise ValueError("SGLANG_PROMPT_PIECE_CACHE_MB must be at least 1")
    name = hashlib.sha256(
        f"{recipe.model}\n{recipe.hf_tokenizer.to_str()}".encode()
    ).digest()
    with _encoders_lock:
        if name not in _encoders:
            _encoders[name] = _checked_encoder(recipe, megabytes << 20, share)
        return _encoders[name]


def _checked_encoder(
    recipe: DeepSeekRecipe, max_bytes: int, verify_share: float
) -> Optional[PromptPieceEncoder]:
    try:
        encoder = PromptPieceEncoder(
            recipe.hf_tokenizer, max_bytes=max_bytes, verify_share=verify_share
        )
        for body in _check_bodies(encoder.added_tokens):
            conversation = recipe.convert(body)
            rendered = recipe.render(conversation)
            expected = recipe.encode_whole(conversation)
            # Twice: encoded, then from the table.
            for _ in range(2):
                ids, _ = encoder.encode(rendered.prompt, rendered.special_ranges)
                if ids != expected:
                    raise ValueError("its ids differ from the whole encoding")
    except Exception as error:  # noqa: BLE001
        logger.warning(
            "Prompt piece cache refused, prompts are encoded whole: %s", error
        )
        return None
    encoder.table.clear()
    logger.info(
        "Prompt piece cache: on, at most %d MB, whole encoding compared on %g of the "
        "requests",
        max_bytes >> 20,
        verify_share,
    )
    return encoder


def _check_bodies(added_tokens: Sequence[str]) -> list[dict[str, Any]]:
    """Conversations whose texts spell every added token, whole and cut short."""
    spelled = "x".join(added_tokens)
    halves = " ".join(
        token[len(token) // 2 :] + token[: len(token) // 2] for token in added_tokens
    )
    openings = [token[:-1] for token in added_tokens[:64]]
    messages = [
        {"role": "system", "content": spelled},
        {"role": "user", "content": halves},
        {
            "role": "assistant",
            "content": f"é{spelled}\n",
            "reasoning_content": halves,
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "f", "arguments": json.dumps({"a": spelled})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": f"\n{halves} "},
    ]
    for opening in openings:
        messages += [
            {"role": "user", "content": opening},
            {"role": "assistant", "content": f" {opening}"},
        ]
    messages.append({"role": "user", "content": "汉字 \U0001f642"})
    return [{"messages": messages, "thinking": thinking} for thinking in (True, False)]


def active() -> bool:
    """Whether prompts go through a piece cache in this process."""
    return any(encoder and encoder.enabled for encoder in list(_encoders.values()))


def compare_next_prompt() -> None:
    """Called when the server is up: the prompts encoded until then were its own (the
    adapters' defaults, the warmup) and took the sample meant for the first request."""
    for encoder in list(_encoders.values()):
        if encoder is not None:
            encoder.compare_next()


def update(values: Mapping[str, Any]) -> bool:
    """Apply `/set_internal_state` values; False, and nothing changed, if one of them
    is unknown or invalid or the cache was not started, or was turned off by a
    mismatch."""
    encoders = [encoder for encoder in _encoders.values() if encoder is not None]
    enable = values.get(ENABLE_KEY, 0)
    share = values.get(VERIFY_KEY, 0)
    if (
        not encoders
        or values.keys() - CONTROL_KEYS
        or enable not in (0, 1)
        or not isinstance(share, (int, float))
        or not 0 <= share <= 1
        or (enable and any(encoder.distrusted for encoder in encoders))
    ):
        logger.warning("Prompt piece cache: update rejected: %s", dict(values))
        return False
    for encoder in encoders:
        if VERIFY_KEY in values:
            encoder.verify_share = float(share)
        if ENABLE_KEY in values:
            encoder.set_enabled(bool(enable))
    logger.info("Prompt piece cache: updated: %s", dict(values))
    return True
