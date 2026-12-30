"""SGLANG_PP_DSPARK_FORCED_TEXT on the toy ring of pp_dspark_toy_ring.py.

A request that names a known text must be served that text, on every stage, through the
verify rounds it always gets, and leave the target's log-probabilities of every token of
it: the rows of its dump are the toy target's own after the text so far, each once, in
order. The requests beside it say what they say without the switch, and with the switch
unset the program is the program it was cut from.
"""

import ast
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from pp_dspark_forced_fold import fold_forced_text_off
from pp_dspark_toy_ring import (
    VOCAB,
    WIDTH,
    ToyRing,
    plain_output,
    toy_next,
)
from test_pp_dspark_split_round import ToyCard

from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components.dspark_pp_forced import (
    ForcedText,
    forced_text_refusal,
)
from sglang.srt.speculative.dspark_components.dspark_pp_launch import pp_dspark_refusal
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SOURCES = (
    "environ.py",
    "speculative/dspark_components/dspark_pp_launch.py",
    "speculative/dspark_components/dspark_pp_round.py",
    "speculative/dspark_components/dspark_worker_v2.py",
)
PROMPT = 8


class ForcedRing(ToyRing):
    """The toy ring whose last stage has the prompt pass's hook of the real worker."""

    def __init__(self, requests, **kwargs):
        super().__init__(requests, **kwargs)
        last = self.stages[-1]
        for req in self.per_stage_reqs[-1].values():
            req.origin_input_ids = req.prompt
        prefill = last._toy_prefill

        def on_prefill(batch, pp_proxy_tensors):
            result = prefill(batch, pp_proxy_tensors)
            if self.last_stage.forced is not None:
                self.last_stage.forced.first_tokens(batch, result.next_token_ids)
            return result

        last._toy_prefill = on_prefill


class _ForcedCase(CustomTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        rng = random.Random(5)
        # Texts the toy target would never say.
        self.texts = {
            f"t{i}": [rng.randrange(3, VOCAB) for _ in range(PROMPT + 40 + i)]
            for i in range(9)
        }
        with open(os.path.join(self.folder, "toy.jsonl"), "w") as f:
            for name, ids in self.texts.items():
                f.write(json.dumps({"id": name, "ids": ids}) + "\n")

    def _forced(self, num, run, gap=0):
        return [
            {
                "rid": f"forced:toy:{run}:t{i}",
                "prompt": self.texts[f"t{i}"][:PROMPT],
                "max_new": len(self.texts[f"t{i}"]) - PROMPT,
                "arrival": i * gap,
            }
            for i in range(num)
        ]

    def _run(self, requests, *, folder=None, split=False, first=False, **kwargs):
        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(True),
            envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(True),
            envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(split),
            envs.SGLANG_PP_DSPARK_ACCEPT_FIRST.override(first),
            envs.SGLANG_PP_DSPARK_FORCED_TEXT.override(folder),
        ):
            ring = ForcedRing(requests, **kwargs)
            if split:
                ToyCard(ring, "mixed")
            ring.run(timeout=120)
        return ring

    def _dump(self, run, name):
        path = os.path.join(self.folder, "dump", "toy", run, name + ".npz")
        with np.load(path) as z:
            return {key: z[key] for key in z.files}

    def _assert_text_and_rows(self, ring, requests, run):
        """The output is the text on every stage; the dump is the target's row for
        each of its tokens after the first, which the prompt pass predicts."""
        passes = []
        for i, r in enumerate(requests):
            ids = self.texts[f"t{i}"]
            for stage in ring.stages:
                self.assertEqual(stage.finished_rids[r["rid"]], ids[PROMPT:])
            z = self._dump(run, f"t{i}")
            want = list(range(PROMPT, len(ids) - 1))
            self.assertEqual(z["positions"].tolist(), want)
            self.assertEqual(z["targets"].tolist(), ids[PROMPT + 1 :])
            self.assertEqual(int(z["rows_off_text"]), 0)
            for row, at in enumerate(want):
                logits = torch.zeros(VOCAB)
                logits[toy_next(ids[: at + 1])] = 10.0
                logprobs = torch.log_softmax(logits, dim=-1)
                self.assertEqual(z["logq_target"][row], logprobs[ids[at + 1]].item())
                self.assertEqual(z["top_idx"][row][0], toy_next(ids[: at + 1]))
                self.assertEqual(z["top_val"][row][0], logprobs.max().item())
            passes.append((z["pass_rows"], z["verify"]))
        return passes


class TestForcedText(_ForcedCase):
    def test_one_stream_a_slot_and_shared_slots(self):
        for num, micro_batch, run in ((1, 9, "one"), (3, 1, "each"), (9, 3, "shared")):
            with self.subTest(run=run):
                requests = self._forced(num, run)
                ring = self._run(
                    requests, folder=self.folder, max_micro_batch=micro_batch
                )
                for rows, verify in self._assert_text_and_rows(ring, requests, run):
                    # The round behind a prompt pass has no chain yet: one row.
                    self.assertEqual(verify.tolist()[:2], [False, True])
                    self.assertLessEqual(int(rows[verify].max()), micro_batch * WIDTH)
                    full = rows[verify] == min(micro_batch, num) * WIDTH
                    self.assertGreater(full.mean(), 0.5)

    def test_the_switches_that_move_host_work_leave_the_same_rows(self):
        dumps = {}
        for run, split, first in (
            ("whole", False, False),
            ("split", True, False),
            ("first", True, True),
        ):
            requests = self._forced(6, run, gap=3)
            ring = self._run(
                requests, folder=self.folder, split=split, first=first, seed=2
            )
            self._assert_text_and_rows(ring, requests, run)
            dumps[run] = [self._dump(run, f"t{i}") for i in range(6)]
        for run in ("split", "first"):
            for want, got in zip(dumps["whole"], dumps[run]):
                for key in want:
                    np.testing.assert_array_equal(got[key], want[key], f"{run} {key}")

    def test_the_requests_beside_it_are_served_as_without_the_switch(self):
        others = [
            {"rid": f"r{i}", "prompt": [5 + i, 9, 11], "max_new": 50, "arrival": i}
            for i in range(3)
        ]
        # A text nobody has, and a prompt that starts another text.
        others.append(dict(self._forced(1, "x")[0], rid="forced:toy:x:none"))
        others.append(dict(self._forced(1, "x")[0], rid="forced:toy:x:t3"))
        requests = self._forced(3, "beside") + others
        ring = self._run(requests, folder=self.folder, max_micro_batch=3)
        self._assert_text_and_rows(ring, requests[:3], "beside")
        for r in others:
            want = plain_output(r["prompt"], r["max_new"])
            for stage in ring.stages:
                self.assertEqual(stage.finished_rids[r["rid"]], want, r["rid"])
        self.assertFalse(os.path.exists(os.path.join(self.folder, "dump", "toy", "x")))

    def test_past_its_text_a_request_goes_on_by_itself(self):
        """Asked for more tokens than its text has: the text, then the target's own
        continuation of it, and a dump of the text's rows alone."""
        extra = 2 * WIDTH
        requests = self._forced(6, "past", gap=1)
        for r in requests:
            r["max_new"] += extra
        ring = self._run(requests, folder=self.folder, max_micro_batch=3)
        for i, r in enumerate(requests):
            ids = self.texts[f"t{i}"]
            want = ids[PROMPT:] + plain_output(ids, extra)
            for stage in ring.stages:
                self.assertEqual(stage.finished_rids[r["rid"]], want)
            z = self._dump("past", f"t{i}")
            self.assertEqual(z["positions"].tolist(), list(range(PROMPT, len(ids) - 1)))
            self.assertEqual(int(z["rows_off_text"]), 0)

    def test_unset_nothing_is_forced(self):
        requests = self._forced(2, "unset")
        ring = self._run(requests)
        self.assertIsNone(ring.last_stage.forced)
        for r in requests:
            want = plain_output(r["prompt"], r["max_new"])
            self.assertEqual(ring.stages[0].finished_rids[r["rid"]], want)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "dump")))

    def test_a_block_that_is_not_the_text_is_counted(self):
        """Control: a relay that hands a verify another token than the text's."""
        requests = self._forced(3, "fault")
        chain = ForcedText.chain

        def faulty(forced, rids, new_seq_lens, rows):
            rows = chain(forced, rids, new_seq_lens, rows)
            if new_seq_lens[0] > PROMPT + 20:
                rows[0, 2] = (rows[0, 2] + 1) % VOCAB
            return rows

        with mock.patch.object(ForcedText, "chain", faulty):
            self._run(requests, folder=self.folder)
        self.assertTrue(
            all(int(self._dump("fault", f"t{i}")["rows_off_text"]) for i in range(3))
        )


class TestTheWorkersHook(CustomTestCase):
    def test_the_prompt_pass_asks_the_last_stage(self):
        """What the toy ring stands in for: the real prompt pass gives the text its
        first token before the token goes anywhere."""
        source = Path(DSparkWorkerV2._forward_prefill.__code__.co_filename)
        tree = ast.parse(source.read_text())
        (prefill,) = (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_forward_prefill"
        )
        body = [ast.unparse(node) for node in prefill.body]
        (hook,) = (i for i, text in enumerate(body) if "forced.first_tokens" in text)
        self.assertIn("first_tokens(batch, next_token_ids)", body[hook])
        self.assertIn("next_token_ids = batch_output.next_token_ids", body[:hook])
        later = [
            i for i, text in enumerate(body) if "bonus_tokens=next_token_ids" in text
        ]
        self.assertGreater(min(later), hook)


class TestRefusals(CustomTestCase):
    def _cfg(self, **kwargs):
        values = dict(glp_alpha_per_request=False, host="127.0.0.1", tp_size=1)
        return SimpleNamespace(**{**values, **kwargs})

    def test_only_an_unsteered_server_of_this_host(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            envs.SGLANG_PP_DSPARK_FORCED_TEXT.override(folder),
        ):
            self.assertIsNone(forced_text_refusal(self._cfg()))
            self.assertIn(
                "--glp-alpha-per-request",
                forced_text_refusal(self._cfg(glp_alpha_per_request=True)),
            )
            for host in ("0.0.0.0", "::", "10.0.0.5"):
                self.assertIn("--host", forced_text_refusal(self._cfg(host=host)))
            self.assertIn("one card", forced_text_refusal(self._cfg(tp_size=2)))
            vector = {"WEIGHTLESS_STEER_PATH": "/v.glp"}
            for steer, refused in (
                (vector, True),
                ({**vector, "WEIGHTLESS_STEER_ALPHA": ""}, True),
                ({**vector, "WEIGHTLESS_STEER_ALPHA": "2"}, True),
                ({"WEIGHTLESS_STEER_PATH": " "}, False),
                ({"WEIGHTLESS_STEER_ALPHA": "2"}, False),
            ):
                with self.subTest(steer=steer), mock.patch.dict(os.environ, steer):
                    refusal = forced_text_refusal(self._cfg())
                    self.assertEqual("STEER_PATH" in (refusal or ""), refused)
            with envs.SGLANG_PP_DSPARK_VERIFY_SURVIVAL.override(0.5):
                self.assertIn("SURVIVAL", forced_text_refusal(self._cfg()))
            with envs.SGLANG_SIMULATE_ACC_LEN.override(3):
                self.assertIn("ACC_LEN", forced_text_refusal(self._cfg()))
        with envs.SGLANG_PP_DSPARK_FORCED_TEXT.override("/nowhere/at/all"):
            self.assertIn("no folder", forced_text_refusal(self._cfg()))

    def test_the_launch_check_asks(self):
        text = SimpleNamespace(num_hidden_layers=43, dspark_target_layer_ids=[37, 38])
        hf_config = SimpleNamespace(model_type="deepseek_v41", text_config=text)
        cfg = self._cfg(
            attn_dp_size=1,
            attn_cp_size=1,
            disable_overlap_schedule=True,
            speculative_adaptive=False,
            enable_mixed_chunk=False,
            enable_watermark=False,
            enable_lora=False,
            lora_paths=None,
            pp_size=3,
            glp_alpha_per_request=True,
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_DSPARK_EMBED_IN_GRAPH.override(True),
        ):
            self.assertIsNone(pp_dspark_refusal(cfg, hf_config))
            with envs.SGLANG_PP_DSPARK_FORCED_TEXT.override(folder):
                self.assertIn("glp-alpha", pp_dspark_refusal(cfg, hf_config))
                cfg.glp_alpha_per_request = False
                self.assertIsNone(pp_dspark_refusal(cfg, hf_config))

    def test_a_rid_names_no_path(self):
        with tempfile.TemporaryDirectory() as folder:
            forced = ForcedText(folder, width=WIDTH)
            for rid in ("forced:..:a:b", "forced:a:../b:c", "forced:a:b:/etc/x", "r1"):
                batch = SimpleNamespace(
                    reqs=[SimpleNamespace(rid=rid, origin_input_ids=[1])],
                    seq_lens=torch.tensor([1]),
                )
                token = torch.tensor([7])
                forced.first_tokens(batch, token)
                self.assertEqual(token.tolist(), [7])
            self.assertEqual(os.listdir(folder), [])


class TestTheFold(CustomTestCase):
    def test_the_fold_removes_the_switch_and_nothing_else(self):
        before = "def f(self, rows):\n    rows = cat(rows)\n    return pack(rows)\n"
        after = (
            "def f(self, rows):\n    rows = cat(rows)\n"
            "    if self.forced is not None:\n"
            "        rows = self.forced.chain(rows)\n    return pack(rows)\n"
        )
        self.assertEqual(
            ast.dump(fold_forced_text_off(ast.parse(after))),
            ast.dump(ast.parse(before)),
        )
        other = after.replace("cat(rows)", "cat(rows[0])")
        self.assertNotEqual(
            ast.dump(fold_forced_text_off(ast.parse(other))),
            ast.dump(ast.parse(before)),
        )


@unittest.skipUnless(
    os.environ.get("SGLANG_TEST_PP_DSPARK_FORCED_TEXT_BASE_TREE"),
    "needs SGLANG_TEST_PP_DSPARK_FORCED_TEXT_BASE_TREE, the tree the switch was cut from",
)
class TestUnsetIsTheBaseProgram(CustomTestCase):
    def test_every_source_file_folds_to_the_base(self):
        base_root = Path(os.environ["SGLANG_TEST_PP_DSPARK_FORCED_TEXT_BASE_TREE"])
        here = Path(__file__).resolve().parents[4]
        for rel in SOURCES:
            with self.subTest(file=rel):
                base = ast.parse((base_root / "python/sglang/srt" / rel).read_text())
                patched = ast.parse((here / "python/sglang/srt" / rel).read_text())
                self.assertNotEqual(ast.dump(base), ast.dump(patched))
                self.assertEqual(
                    ast.dump(base), ast.dump(fold_forced_text_off(patched))
                )


if __name__ == "__main__":
    unittest.main()
