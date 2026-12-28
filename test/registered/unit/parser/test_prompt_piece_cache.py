"""The prompt piece cache gives the ids of the whole encoding, or steps aside."""

import asyncio
import functools
import gc
import json
import random
import threading
import tracemalloc
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.parser import deepseek_recipe_renderer as renderer
from sglang.srt.parser import prompt_piece_cache
from sglang.srt.parser.prompt_piece_cache import PieceTable, PromptPieceEncoder
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

WORDS = (
    "the server holds a table of ids for text it has seen and encodes the rest "
    "naïve café 汉字 测试 12345 3.14 {} [] <tag> don't _____ \n\n \t end"
)
EDGES = (
    "",
    " ",
    "\n",
    "\u0301",
    "\u200d",
    "\ufeff",
    "é",
    "汉",
    "\U0001f642",
    "<",
    "｜",
    ">",
)


@functools.cache
def toy_tokenizer():
    """A small byte-level BPE with the control tokens deepseek-recipe renders; as in
    the served tokenizer, some of them are not marked special."""
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, trainers

    recipe = renderer.load_deepseek_recipe()
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.train_from_iterator(
        [WORDS] * 4,
        trainers.BpeTrainer(
            vocab_size=600,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    names = [name for name in dir(recipe.SpecialToken) if name[0].isupper()]
    spellings = [getattr(recipe.SpecialToken, name).default_str() for name in names]
    spellings += [renderer.IMAGE_TOKEN, *renderer.TASK_TOKENS.values()]
    spellings = list(dict.fromkeys(spellings))
    tokenizer.add_special_tokens(
        [AddedToken(text, special=True, normalized=False) for text in spellings[::2]]
    )
    tokenizer.add_tokens(
        [AddedToken(text, special=False, normalized=False) for text in spellings[1::2]]
    )
    return tokenizer


class PieceCacheCase(CustomTestCase):
    share = 0.0
    megabytes = 8

    def setUp(self):
        super().setUp()
        registry = patch.object(prompt_piece_cache, "_encoders", {})
        registry.start()
        self.addCleanup(registry.stop)
        metrics = patch.object(prompt_piece_cache, "_metrics_or_none", lambda: None)
        metrics.start()
        self.addCleanup(metrics.stop)

    def recipe(self, enabled=True, spec="dsv41"):
        with (
            envs.SGLANG_PROMPT_PIECE_CACHE.override(enabled),
            envs.SGLANG_PROMPT_PIECE_CACHE_MB.override(self.megabytes),
            envs.SGLANG_PROMPT_PIECE_CACHE_VERIFY.override(self.share),
        ):
            return renderer.DeepSeekRecipe(spec, toy_tokenizer())

    def hostile_text(self, rng):
        added = [t.content for t in toy_tokenizer().get_added_tokens_decoder().values()]
        parts = [rng.choice(EDGES)]
        for _ in range(rng.randint(0, 12)):
            token = rng.choice(added)
            cut = rng.randint(1, len(token))
            parts.append(
                rng.choice((token, token[:cut], token[cut:], *WORDS.split(" ")))
            )
        return "".join(parts) + rng.choice(EDGES)

    def turn(self, rng, number):
        call = {
            "id": f"call_{number}",
            "type": "function",
            "function": {
                "name": "f",
                "arguments": json.dumps({"a": self.hostile_text(rng)}),
            },
        }
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.hostile_text(rng)},
                    {"type": "image_url", "image_url": {"url": f"http://x/{number}"}},
                    {"type": "text", "text": renderer.IMAGE_TOKEN},
                ],
            },
            {
                "role": "assistant",
                "content": self.hostile_text(rng),
                "reasoning_content": self.hostile_text(rng),
                "tool_calls": [call],
            },
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": self.hostile_text(rng),
            },
        ]


class TestPieceIds(PieceCacheCase):
    def test_ids_equal_the_whole_encoding(self):
        rng = random.Random(1)
        whole, pieces = self.recipe(enabled=False), self.recipe()
        self.assertIsNone(whole._piece_encoder)
        for session in range(40):
            messages = [{"role": "system", "content": self.hostile_text(rng)}]
            for number in range(4):
                messages += self.turn(rng, number)
                body = {"messages": messages, "thinking": session % 2 == 0}
                urls, whole_urls = [], []
                self.assertEqual(
                    pieces.encode(body, image_urls=urls),
                    whole.encode(body, image_urls=whole_urls),
                )
                self.assertEqual(urls, whole_urls)
                self.assertEqual(len(urls), number + 1)
        self.assertEqual(pieces._piece_encoder.results["served"], 160)
        self.assertEqual(pieces._piece_encoder.results["failed"], 0)

    def test_the_served_tokenizer_would_give_other_ids(self):
        """Without the copy that has no added tokens the texts above do differ."""
        whole, pieces = self.recipe(enabled=False), self.recipe()
        pieces._piece_encoder._text_tokenizer = toy_tokenizer()
        body = {
            "messages": [{"role": "user", "content": "a <think> b"}],
            "thinking": False,
        }
        self.assertNotEqual(pieces.encode(body), whole.encode(body))

    def test_only_new_pieces_are_encoded(self):
        recipe = self.recipe()
        encoder = recipe._piece_encoder

        def encode(messages):
            conversation = recipe.convert({"messages": messages, "thinking": False})
            rendered = recipe.render(conversation)
            return encoder.encode(rendered.prompt, rendered.special_ranges)

        rng = random.Random(2)
        messages = self.turn(rng, 0) + self.turn(rng, 1)
        encode(messages)
        self.assertEqual(encode(messages)[1], 0)
        new = ["the server encodes the rest", "a table of ids"]
        messages.append({"role": "assistant", "content": new[0]})
        messages.append({"role": "user", "content": new[1]})
        ids, num_encoded = encode(messages)
        encodings = encoder._text_tokenizer.encode_batch(new)
        self.assertEqual(num_encoded, sum(len(encoding.ids) for encoding in encodings))
        self.assertGreater(len(ids), 5 * num_encoded)

    def test_right_under_eviction_and_threads(self):
        rng = random.Random(3)
        whole, pieces = self.recipe(enabled=False), self.recipe()
        encoder = pieces._piece_encoder
        encoder.table.max_bytes = 20 * prompt_piece_cache._ENTRY_OVERHEAD_BYTES
        bodies = []
        for session in range(24):
            messages = [m for number in range(4) for m in self.turn(rng, number)]
            bodies.append({"messages": messages, "thinking": bool(session % 2)})
        expected = [whole.encode(body) for body in bodies]
        wrong = []

        def work(start):
            for index in range(start, start + 3 * len(bodies)):
                index %= len(bodies)
                if pieces.encode(bodies[index]) != expected[index]:
                    wrong.append(index)

        threads = [threading.Thread(target=work, args=(5 * i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(wrong, [])
        self.assertEqual(encoder.results["failed"], 0)
        self.assertLessEqual(encoder.table.num_bytes, encoder.table.max_bytes)
        self.assertGreater(len(encoder.table), 0)

    def test_messages_route_takes_images_from_the_same_render(self):
        pieces = self.recipe()
        conversation = pieces.convert(
            {"messages": self.turn(random.Random(4), 7), "thinking": False}
        )
        urls = []
        with patch.object(pieces, "render", wraps=pieces.render) as render:
            pieces.encode_conversation(conversation, image_urls=urls)
        self.assertEqual(urls, ["http://x/7"])
        self.assertEqual(render.call_count, 1)


class TestPieceTable(CustomTestCase):
    def test_least_recently_used_out(self):
        size = 40 + prompt_piece_cache._ENTRY_OVERHEAD_BYTES
        table = PieceTable(3 * size)
        for name in (b"a", b"b", b"c"):
            table.add({name: bytes(40)})
        table.lookup([b"a"])
        table.add({b"d": bytes(40)})
        self.assertEqual(
            set(table.lookup([b"a", b"b", b"c", b"d"])), {b"a", b"c", b"d"}
        )
        table.add({b"a": bytes(40)})
        self.assertEqual(table.num_bytes, 3 * size)
        table.add({b"e": bytes(4 * size)})
        self.assertEqual((len(table), table.num_bytes), (0, 0))

    def test_counted_memory_covers_the_real_memory(self):
        for ids in (1, 12, 200):
            with self.subTest(ids=ids):
                gc.collect()
                tracemalloc.start()
                table = PieceTable(1 << 30)
                # Just past a growth of the dict, where a slot costs most.
                for number in range(22000):
                    table.add({number.to_bytes(16): bytes(4 * ids)})
                real, _ = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                self.assertLessEqual(real, table.num_bytes)

    def test_holds_digests_and_ids_only(self):
        encoder = PromptPieceEncoder(toy_tokenizer(), max_bytes=1 << 20)
        ids, _ = encoder.encode("some private text", [])
        ((digest, kept),) = encoder.table._ids.items()
        self.assertEqual((len(digest), len(kept)), (16, 4 * len(ids)))
        other = PromptPieceEncoder(toy_tokenizer(), max_bytes=1 << 20)
        other.encode("some private text", [])
        self.assertNotIn(digest, other.table._ids)


class TestChecks(PieceCacheCase):
    body = {
        "messages": [{"role": "user", "content": "the server holds a table"}],
        "thinking": False,
    }

    def corrupt(self, encoder):
        for digest, ids in encoder.table._ids.items():
            encoder.table._ids[digest] = bytes(len(ids))

    def test_a_mismatch_serves_the_whole_encoding_and_ends_the_cache(self):
        whole, pieces = self.recipe(enabled=False), self.recipe()
        encoder = pieces._piece_encoder
        expected = whole.encode(self.body)
        self.assertEqual(pieces.encode(self.body), expected)
        self.assertTrue(prompt_piece_cache.active())
        self.corrupt(encoder)
        self.assertTrue(prompt_piece_cache.update({"prompt_piece_cache_verify": 1}))
        with self.assertLogs(prompt_piece_cache.logger, "ERROR") as logs:
            self.assertEqual(pieces.encode(self.body), expected)
        self.assertNotIn("server holds", "".join(logs.output))
        self.assertEqual(encoder.results["mismatch"], 1)
        self.assertEqual(len(encoder.table), 0)
        self.assertFalse(prompt_piece_cache.active())
        self.assertEqual(pieces.encode(self.body), expected)
        self.assertEqual(encoder.results["served"], 1)
        self.assertFalse(prompt_piece_cache.update({"prompt_piece_cache": 1}))
        self.assertFalse(prompt_piece_cache.active())

    def test_the_bytes_gauge_reads_zero_after_a_mismatch(self):
        recipe = self.recipe()
        encoder = recipe._piece_encoder
        metrics = Mock(requests=defaultdict(Mock), tokens=defaultdict(Mock))
        with patch.object(prompt_piece_cache, "_metrics_or_none", lambda: metrics):
            recipe.encode(self.body)
            self.assertGreater(metrics.table_bytes.set.call_args.args[0], 0)
            self.corrupt(encoder)
            encoder.verify_share = 1.0
            recipe.encode(self.body)
        self.assertEqual(encoder.results["mismatch"], 1)
        metrics.table_bytes.set.assert_called_with(0)
        metrics.active.set.assert_called_with(False)

    def test_a_failure_serves_the_whole_encoding(self):
        whole, pieces = self.recipe(enabled=False), self.recipe()
        encoder = pieces._piece_encoder
        with patch.object(encoder, "_encode_texts", side_effect=RuntimeError("text")):
            with self.assertLogs(prompt_piece_cache.logger, "WARNING") as logs:
                for _ in range(3):
                    self.assertEqual(pieces.encode(self.body), whole.encode(self.body))
        self.assertEqual(len(logs.output), 1)
        self.assertNotIn("text", logs.output[0].replace("prompt", ""))
        self.assertEqual(encoder.results["failed"], 3)
        self.assertTrue(encoder.enabled)

    def test_wrong_ids_at_start_refuse_the_cache(self):
        with patch.object(
            PromptPieceEncoder, "_special_id", lambda self, spelling: bytes(4)
        ):
            with self.assertLogs(prompt_piece_cache.logger, "WARNING"):
                recipe = self.recipe()
        self.assertIsNone(recipe._piece_encoder)
        self.assertFalse(prompt_piece_cache.active())
        recipe.encode(self.body)

    def test_a_truncating_tokenizer_is_refused(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_str(toy_tokenizer().to_str())
        tokenizer.enable_truncation(4096)
        with self.assertRaises(ValueError):
            PromptPieceEncoder(tokenizer, max_bytes=1 << 20)

    def test_one_cache_for_all_recipes_of_a_tokenizer(self):
        first, second = self.recipe(), self.recipe()
        self.assertIs(first._piece_encoder, second._piece_encoder)
        self.assertIsNot(first._piece_encoder, self.recipe(spec="dsv4")._piece_encoder)


class TestVerifiedShare(PieceCacheCase):
    share = 0.25

    def test_first_request_and_then_the_share(self):
        recipe = self.recipe()
        verified = []
        for _ in range(9):
            before = recipe._piece_encoder.results["verified"]
            recipe.encode(TestChecks.body)
            verified.append(recipe._piece_encoder.results["verified"] - before)
        self.assertEqual(verified[0], 1)
        self.assertEqual(sum(verified), 3)


class TestFirstRequestAfterTheStart(PieceCacheCase):
    share = 0.01

    def server_up(self):
        from sglang.srt.entrypoints import http_server

        state = SimpleNamespace(tokenizer_manager=SimpleNamespace(server_status=None))
        serving = SimpleNamespace(checkpoint_prepare_on_startup=False)
        spec = SimpleNamespace(speculative_token_map_record=False)
        with (
            patch.object(http_server, "_global_state", state),
            patch.object(http_server, "get_serving", return_value=serving),
            patch.object(http_server, "get_spec", return_value=spec),
        ):
            http_server._mark_server_up(None)
        self.assertEqual(
            state.tokenizer_manager.server_status, http_server.ServerStatus.Up
        )

    def adapter(self):
        from sglang.srt.entrypoints.openai.serving_deepseek_recipe import (
            DeepSeekRecipeChatEncodingAdapter,
        )

        with (
            envs.SGLANG_PROMPT_PIECE_CACHE.override(True),
            envs.SGLANG_PROMPT_PIECE_CACHE_VERIFY.override(self.share),
        ):
            return DeepSeekRecipeChatEncodingAdapter(
                chat_encoding_spec="dsv41",
                tokenizer=SimpleNamespace(backend_tokenizer=toy_tokenizer()),
                reasoning_parser=None,
                tool_call_parser=None,
                chat_hooks=None,
                default_chat_template_kwargs=None,
            )

    def test_compared_though_the_server_encoded_prompts_of_its_own(self):
        # One adapter for each route and one for the warmup, each encoding its defaults.
        recipes = [self.adapter().deepseek_recipe for _ in range(4)]
        encoder = recipes[0]._piece_encoder
        recipes[3].encode(TestChecks.body)
        self.server_up()
        verified = []
        for index in range(150):
            before = encoder.results["verified"]
            recipes[index % 3].encode(TestChecks.body)
            verified.append(encoder.results["verified"] - before)
        self.assertEqual(verified[0], 1)
        self.assertEqual(sum(verified), 2)
        self.assertEqual(encoder.results["mismatch"] + encoder.results["failed"], 0)

    def test_a_share_of_zero_compares_nothing(self):
        self.share = 0.0
        recipe = self.recipe()
        self.server_up()
        recipe.encode(TestChecks.body)
        self.assertEqual(recipe._piece_encoder.results["verified"], 0)


class TestControl(PieceCacheCase):
    def set_state(self, values, workers=1):
        manager = SimpleNamespace(
            auto_create_handle_loop=lambda: None,
            set_internal_state_communicator=AsyncMock(
                return_value=[SimpleNamespace(updated="scheduler")]
            ),
        )
        serving = SimpleNamespace(tokenizer_worker_num=workers)
        with patch(
            "sglang.srt.managers.tokenizer_control_mixin.get_serving",
            return_value=serving,
        ):
            return asyncio.run(
                TokenizerControlMixin.set_internal_state(
                    manager, SetInternalStateReq(server_args=values)
                )
            )

    def test_pause_and_resume(self):
        recipe = self.recipe()
        encoder = recipe._piece_encoder
        recipe.encode(TestChecks.body)
        kept = len(encoder.table)
        self.assertEqual(self.set_state({"prompt_piece_cache": 0}), [True])
        self.assertFalse(prompt_piece_cache.active())
        recipe.encode(TestChecks.body)
        self.assertEqual(encoder.results["served"], 1)
        self.assertEqual(
            self.set_state({"prompt_piece_cache": 1, "prompt_piece_cache_verify": 0.5}),
            [True],
        )
        self.assertEqual((encoder.enabled, encoder.verify_share), (True, 0.5))
        self.assertEqual(len(encoder.table), kept)

    def test_rejected(self):
        self.assertEqual(self.set_state({"prompt_piece_cache": 1}), [False])
        encoder = self.recipe()._piece_encoder
        for values in (
            {"prompt_piece_cache": 2},
            {"prompt_piece_cache": None},
            {"prompt_piece_cache_verify": 1.5},
            {"prompt_piece_cache_verify": None},
            {"prompt_piece_cache_verify": "0.5"},
            {"prompt_piece_cache_verify": [0.5]},
            {"prompt_piece_cache_verify": float("nan")},
            {"prompt_piece_cache": 0, "pp_max_micro_batch_size": 2},
        ):
            with self.subTest(values=values):
                self.assertEqual(self.set_state(values), [False])
        self.assertEqual(self.set_state({"prompt_piece_cache": 0}, workers=2), [False])
        self.assertTrue(encoder.enabled)

    def test_other_keys_go_to_the_scheduler(self):
        self.recipe()
        self.assertEqual(self.set_state({"pp_max_micro_batch_size": 2}), ["scheduler"])


class TestMessagesRoute(PieceCacheCase):
    def converted_in(self):
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        return asyncio.run(AnthropicServing._converted(threading.get_ident))

    def test_off_the_event_loop_only_while_on(self):
        here = threading.get_ident()
        self.assertEqual(self.converted_in(), here)
        self.recipe()
        self.assertNotEqual(self.converted_in(), here)
        prompt_piece_cache.update({"prompt_piece_cache": 0})
        self.assertEqual(self.converted_in(), here)


if __name__ == "__main__":
    unittest.main()
