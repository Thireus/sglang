"""Measurement only, never proposed: known text replayed through the verify rounds.

A KLD or a PPL from prompt windows never runs a decode round, so it cannot judge a
kernel at the rows a verify gives it (width rows a request, a few requests a
micro-batch). With SGLANG_PP_DSPARK_FORCED_TEXT=<folder> the last stage says the next
tokens of a known text in place of its own, for the requests that name one, and writes
the log-probabilities of every row that predicted them. Everything else is the round a
request always gets: the verify, the accept and the draft run, and only their tokens
are replaced.

A request names its text by its rid, ``forced:<set>:<run>:<id>``, and sends the text's
first tokens as its prompt. ``<folder>/<set>.jsonl`` holds the texts, one
``{"id": ..., "ids": [...]}`` a line. When the request ends,
``<folder>/dump/<set>/<run>/<id>.npz`` holds one row per predicted token, in order:
``positions`` (of the row's input token), ``targets``, ``logq_target``, the top
``top_val`` and ``top_idx``, ``pass_rows`` (the rows of the forward the row was in),
``verify`` (False for a plain round's row) and ``rows_off_text`` (rows whose input
tokens were not the text's, which nothing but a fault in the relay can make). Ids and
numbers only. Any other request is served as without the switch.

A launch that steers or that listens beyond this host is refused, and a launch without
the switch never imports this.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

import msgspec
import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.sampling.verify_accept import BlockAccept

logger = logging.getLogger(__name__)

TOP_K = 1024
_RID = re.compile(r"forced:([\w-]+):([\w-]+):([\w-]+)")
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def forced_text_refusal(cfg: Any) -> Optional[str]:
    """Why this launch may not replay known text, or None."""
    name = "SGLANG_PP_DSPARK_FORCED_TEXT"
    folder = envs.SGLANG_PP_DSPARK_FORCED_TEXT.get()
    if not os.path.isdir(folder):
        return f"{name} names no folder"
    if cfg.glp_alpha_per_request:
        return f"{name} does not run with --glp-alpha-per-request"
    # The path alone steers: an unset strength means the vector's own default.
    if os.environ.get("WEIGHTLESS_STEER_PATH", "").strip():
        return f"{name} does not run with WEIGHTLESS_STEER_PATH"
    if cfg.host not in _LOOPBACK:
        return f"{name} serves this host only, not --host {cfg.host}"
    if cfg.tp_size > 1:
        return f"{name} needs one card a stage"
    if float(envs.SGLANG_PP_DSPARK_VERIFY_SURVIVAL.get() or 0.0) > 0.0:
        return f"{name} reads every verify row: no SGLANG_PP_DSPARK_VERIFY_SURVIVAL"
    if envs.SGLANG_SIMULATE_ACC_LEN.get() > 0:
        return f"{name} does not run with SGLANG_SIMULATE_ACC_LEN"
    return None


class _Row(NamedTuple):
    position: int
    pass_rows: int
    verify: bool
    logq_target: torch.Tensor
    top_val: torch.Tensor
    top_idx: torch.Tensor


class _Replay:
    """One request's text and the rows recorded so far."""

    def __init__(self, ids: List[int], path: str) -> None:
        self.ids = ids
        self.path = path
        self.prompt_len: Optional[int] = None
        self.rows: List[_Row] = []
        self.rows_off_text = 0

    def next_tokens(self, seq_len: int, width: int) -> List[int]:
        """The tokens the rows at ``seq_len`` and after it predict."""
        return self.ids[seq_len + 1 : seq_len + 1 + width]


class ForcedText:
    def __init__(self, folder: str, *, width: int, top_k: int = TOP_K) -> None:
        self.folder = folder
        self.width = int(width)
        self.top_k = int(top_k)
        self._texts: Dict[str, Dict[str, List[int]]] = {}
        self._replays: Dict[str, _Replay] = {}

    @classmethod
    def from_env(cls, *, width: int) -> ForcedText:
        folder = envs.SGLANG_PP_DSPARK_FORCED_TEXT.get()
        logger.warning(
            "Known text is replayed through the verify rounds for requests named "
            "forced:<set>:<run>:<id>, from %s: a measurement, not a server.",
            folder,
        )
        return cls(folder, width=width)

    # ---- the texts ---------------------------------------------------------------

    def _load(self, name: str) -> Dict[str, List[int]]:
        texts = self._texts.get(name)
        if texts is None:
            texts = {}
            path = os.path.join(self.folder, name + ".jsonl")
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            entry = json.loads(line)
                            texts[entry["id"]] = entry["ids"]
            self._texts[name] = texts
        return texts

    def first_tokens(self, batch, next_token_ids: Optional[torch.Tensor]) -> None:
        """A prompt pass: the token after a named request's tokens so far is the
        text's. Written in place, where the pass's own token would be read."""
        if next_token_ids is None:
            return
        seq_lens = batch.seq_lens.tolist()
        for row, req in enumerate(batch.reqs):
            match = _RID.fullmatch(req.rid)
            if match is None:
                continue
            prompt = list(req.origin_input_ids)
            replay = self._replays.get(req.rid)
            if replay is None:
                name, run, text = match.groups()
                ids = self._load(name).get(text)
                if (
                    ids is None
                    or ids[: len(prompt)] != prompt
                    or len(ids) <= len(prompt)
                ):
                    logger.error("%s: its prompt starts no known text", req.rid)
                    continue
                path = os.path.join(self.folder, "dump", name, run, text + ".npz")
                replay = self._replays[req.rid] = _Replay(ids, path)
                replay.prompt_len = len(prompt)
            if seq_lens[row] < len(replay.ids):
                next_token_ids[row] = replay.ids[seq_lens[row]]

    # ---- the rounds --------------------------------------------------------------

    def _record(self, replay, seq_len, logits, targets, *, pass_rows, verify) -> None:
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        rows = torch.arange(len(targets), device=logprobs.device)
        ids = torch.tensor(targets, dtype=torch.int64, device=logprobs.device)
        top = logprobs.topk(min(self.top_k, logprobs.shape[-1]), dim=-1)
        logq, val = logprobs[rows, ids].cpu(), top.values.cpu()
        idx = top.indices.int().cpu()
        for i in range(len(targets)):
            replay.rows.append(
                _Row(seq_len + i, pass_rows, verify, logq[i], val[i], idx[i])
            )

    def accept(
        self,
        rids: Sequence[str],
        prefix_lens: torch.Tensor,
        has_chain: Sequence[bool],
        verify_ids_2d: torch.Tensor,
        logits: torch.Tensor,
        accept: BlockAccept,
    ) -> BlockAccept:
        """A verify round's accept with the text's tokens in the named requests'
        rows. A row without a chain verified its first token alone."""
        if not any(rid in self._replays for rid in rids):
            return accept
        lens, tokens = accept.accept_lens.clone(), accept.tokens.clone()
        bonus, new_lens = accept.bonus_tokens.clone(), accept.new_seq_lens.clone()
        correct = accept.num_correct_drafts.clone()
        pass_rows = len(rids) * self.width
        seq_lens, block = prefix_lens.tolist(), verify_ids_2d.tolist()
        for row, rid in enumerate(rids):
            replay = self._replays.get(rid)
            if replay is None:
                continue
            at = int(seq_lens[row])
            said = replay.next_tokens(at, self.width if has_chain[row] else 1)
            if not said:
                continue
            n = len(said)
            if block[row][:n] != replay.ids[at : at + n]:
                replay.rows_off_text += 1
            first = row * self.width
            self._record(
                replay,
                at,
                logits[first : first + n],
                said,
                pass_rows=pass_rows,
                verify=True,
            )
            tokens[row, :n] = torch.tensor(said, dtype=tokens.dtype)
            lens[row], correct[row] = n, n - 1
            bonus[row], new_lens[row] = said[-1], at + n
        return msgspec.structs.replace(
            accept,
            accept_lens=lens,
            tokens=tokens,
            bonus_tokens=bonus,
            new_seq_lens=new_lens,
            num_correct_drafts=correct,
        )

    def plain_tokens(
        self,
        rids: Sequence[str],
        prefix_lens: torch.Tensor,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """A plain round's next tokens, the named requests' from their texts."""
        if not any(rid in self._replays for rid in rids):
            return next_token_ids
        said_ids = next_token_ids.clone()
        seq_lens, inputs = prefix_lens.tolist(), input_ids.tolist()
        for row, rid in enumerate(rids):
            replay = self._replays.get(rid)
            said = [] if replay is None else replay.next_tokens(int(seq_lens[row]), 1)
            if not said:
                continue
            at = int(seq_lens[row])
            replay.rows_off_text += inputs[row] != replay.ids[at]
            self._record(
                replay,
                at,
                logits[row : row + 1],
                said,
                pass_rows=len(rids),
                verify=False,
            )
            said_ids.view(-1)[row] = said[0]
        return said_ids

    def chain(
        self, rids: Sequence[str], new_seq_lens: Sequence[int], rows: torch.Tensor
    ) -> torch.Tensor:
        """The next round's rows [bs, width], the named requests' from their texts;
        a block that runs over a text's end is filled with its last token, and a
        request beyond that end keeps its own rows."""
        for row, (rid, at) in enumerate(zip(rids, new_seq_lens)):
            replay = self._replays.get(rid)
            if replay is None or int(at) >= len(replay.ids):
                continue
            ids = replay.ids[int(at) : int(at) + self.width]
            ids = ids + [replay.ids[-1]] * (self.width - len(ids))
            rows[row] = torch.tensor(ids, dtype=rows.dtype)
        return rows

    # ---- the dump ----------------------------------------------------------------

    def finish(self, rid: str) -> None:
        """The request ended: write its rows."""
        replay = self._replays.pop(rid, None)
        if replay is None or not replay.rows:
            return
        rows = replay.rows
        positions = [row.position for row in rows]
        os.makedirs(os.path.dirname(replay.path), exist_ok=True)
        partial = replay.path + ".partial"
        with open(partial, "wb") as f:
            np.savez(
                f,
                positions=np.asarray(positions, np.int32),
                targets=np.asarray([replay.ids[p + 1] for p in positions], np.int32),
                logq_target=torch.stack([row.logq_target for row in rows]).numpy(),
                top_val=torch.stack([row.top_val for row in rows]).numpy(),
                top_idx=torch.stack([row.top_idx for row in rows]).numpy(),
                pass_rows=np.asarray([row.pass_rows for row in rows], np.int32),
                verify=np.asarray([row.verify for row in rows], np.bool_),
                rows_off_text=np.int64(replay.rows_off_text),
                text_len=np.int64(len(replay.ids)),
                prompt_len=np.int64(replay.prompt_len),
            )
        os.replace(partial, replay.path)

    def clear(self) -> None:
        self._replays.clear()
