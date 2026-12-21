"""The GLP unsteered graph set of ``DecodeCudaGraphRunner`` (CPU).

With ``--glp-alpha-per-request`` every decode and verify graph contains the
steering plugin's edit. When the plugin supports it, the runner records every
graph a second time without the edit and replays that one for a batch in which
no request is steered. What is checked here:

* the helpers of ``glp_alpha.py``: the capture scope, the plugin's declaration and
  the host-side reading of a batch;
* when a runner records the second set: only with the alpha rows, the switch on,
  the plugin armed and declared, and never on a subclass;
* the capture loop: each shape is captured with the edit first and without it
  right after, under each other variant, and the scope ends with the capture;
* the capture batch and the graph key of each of the two captures, through the
  runner's own ``capture_prepare`` and ``capture_one_shape``;
* the replay key of ``load_batch``, on both of its paths: chosen from the batch
  it is given at every step, and the graphs with the edit whenever the batch is
  not known to be unsteered;
* with the second set off, the keys and the capture batch are the ones of a build
  without it.
"""

import contextlib
import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt import glp_alpha
from sglang.srt.environ import envs
from sglang.srt.glp_alpha import (
    GLP_UNSTEERED_VARIANT,
    batch_is_unsteered,
    capturing_unsteered_graph,
    unsteered_capture,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    GraphSlot,
    PaddingPolicy,
    build_decode_registry,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as mod
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

WIDTH = 6
MAX_BS = 4


class _Subclass(DecodeCudaGraphRunner):
    pass


class _Runner:
    """Stands in for ``self`` in DecodeCudaGraphRunner's own methods, so that they
    run on CPU without an engine: a test sets the attributes the methods read;
    any other name is the runner class's own attribute, a method bound to this
    object."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)

    def __getattr__(self, name):
        try:
            raw = inspect.getattr_static(DecodeCudaGraphRunner, name)
        except AttributeError:
            raise AttributeError(name) from None
        if hasattr(raw, "__get__"):
            return raw.__get__(self, DecodeCudaGraphRunner)
        return raw


class _PluginState(CustomTestCase):
    """Each test starts with no plugin armed and nothing declared, and leaves the
    process as it found it."""

    def setUp(self):
        super().setUp()
        self._saved = (
            glp_alpha._ARMED,
            glp_alpha._UNSTEERED_GRAPHS,
            glp_alpha._UNSTEERED_CAPTURE,
        )
        glp_alpha._ARMED = glp_alpha._UNSTEERED_GRAPHS = False
        glp_alpha._UNSTEERED_CAPTURE = False

    def tearDown(self):
        (
            glp_alpha._ARMED,
            glp_alpha._UNSTEERED_GRAPHS,
            glp_alpha._UNSTEERED_CAPTURE,
        ) = self._saved
        super().tearDown()

    def arm(self, *, declared=True):
        glp_alpha.mark_per_request_armed(file_sha256=None)
        if declared:
            glp_alpha.mark_unsteered_graphs_supported()


def _rows(n, value=0.0):
    return torch.full((n,), value, dtype=torch.float32)


def _fb(rows, any_steered):
    return SimpleNamespace(glp_alpha_rows=rows, glp_any_steered=any_steered)


class TestHelpers(_PluginState):
    def test_a_batch_is_unsteered_only_when_the_engine_said_so(self):
        cases = (
            # the engine's rows, all at 0, and its own flag
            (_fb(_rows(4), False), True),
            # an idle forward: an empty vector
            (_fb(_rows(0), False), True),
            (_fb(_rows(4, 2.0), True), False),
            # zeros that a capture marks steered
            (_fb(_rows(4), True), False),
            # no rows: the engine carried none into this forward
            (_fb(None, False), False),
            # a flag that is not the engine's bool
            (_fb(_rows(4), None), False),
            (_fb(_rows(4), 0), False),
            # a batch built without the fields
            (SimpleNamespace(glp_alpha_rows=_rows(4)), False),
            (SimpleNamespace(), False),
        )
        for batch, expected in cases:
            with self.subTest(batch=batch):
                self.assertIs(batch_is_unsteered(batch), expected)

    def test_the_capture_scope_ends_with_its_block(self):
        self.assertFalse(capturing_unsteered_graph())
        with unsteered_capture():
            self.assertTrue(capturing_unsteered_graph())
            with unsteered_capture():
                self.assertTrue(capturing_unsteered_graph())
            self.assertTrue(capturing_unsteered_graph())
        self.assertFalse(capturing_unsteered_graph())
        with self.assertRaises(RuntimeError):
            with unsteered_capture():
                raise RuntimeError("a capture that failed")
        self.assertFalse(capturing_unsteered_graph())

    def test_the_declaration_is_separate_from_the_arming(self):
        self.assertFalse(glp_alpha.unsteered_graphs_supported())
        glp_alpha.mark_per_request_armed(file_sha256=None)
        self.assertFalse(glp_alpha.unsteered_graphs_supported())
        glp_alpha.mark_unsteered_graphs_supported()
        self.assertTrue(glp_alpha.unsteered_graphs_supported())
        glp_alpha.mark_unsteered_graphs_supported()
        self.assertTrue(glp_alpha.unsteered_graphs_supported())


class TestWhenTheSecondSetIsRecorded(_PluginState):
    def _records(self, cls=DecodeCudaGraphRunner):
        return mod.glp_unsteered_graphs_off_reason(cls) is None

    def test_all_conditions_are_needed(self):
        # without the alpha rows nothing is steered on this runner (a draft)
        self.arm()
        no_slot = SimpleNamespace(_glp_alpha_slot=None)
        self.assertFalse(DecodeCudaGraphRunner._records_glp_unsteered_graphs(no_slot))
        self.assertTrue(self._records())
        # a subclass builds its own capture and replay keys
        self.assertFalse(self._records(_Subclass))
        with envs.SGLANG_GLP_UNSTEERED_GRAPHS.override(False):
            self.assertFalse(self._records())

    def test_a_plugin_that_does_not_declare_keeps_one_set(self):
        self.assertFalse(self._records())
        self.arm(declared=False)
        self.assertFalse(self._records())
        # declared but never armed: no plugin installed its sites here
        glp_alpha._ARMED = False
        glp_alpha.mark_unsteered_graphs_supported()
        self.assertFalse(self._records())

    def test_the_class_default_is_one_set(self):
        self.assertFalse(DecodeCudaGraphRunner.record_glp_unsteered_graph)
        self.assertIsNone(_Runner()._resolve_glp_variant(_fb(_rows(2), False)))


class TestResolver(CustomTestCase):
    def _runner(self, record):
        return _Runner(record_glp_unsteered_graph=record)

    def test_the_batch_chooses_the_set(self):
        runner = self._runner(True)
        unsteered = _fb(_rows(3), False)
        steered = _fb(_rows(3, 1.5), True)
        no_rows = _fb(None, False)
        self.assertEqual(runner._resolve_glp_variant(unsteered), GLP_UNSTEERED_VARIANT)
        self.assertIsNone(runner._resolve_glp_variant(steered))
        self.assertIsNone(runner._resolve_glp_variant(no_rows))
        self.assertIsNone(runner._resolve_glp_variant(SimpleNamespace()))
        for batch in (unsteered, steered, no_rows):
            self.assertIsNone(self._runner(False)._resolve_glp_variant(batch))

    def test_the_default_key_is_the_one_of_a_build_without_the_set(self):
        runner = self._runner(True)
        key = ShapeKey(size=4, attention_variant="long", logits_variant="shards")
        self.assertIs(runner._with_glp_variant(key, None), key)
        # runners whose keys are not ShapeKeys pass through untouched
        other = (4, None, None)
        self.assertIs(runner._with_glp_variant(other, None), other)
        second = runner._with_glp_variant(key, GLP_UNSTEERED_VARIANT)
        self.assertEqual(
            second,
            ShapeKey(
                size=4,
                attention_variant="long",
                logits_variant="shards",
                glp_variant=GLP_UNSTEERED_VARIANT,
            ),
        )
        self.assertNotEqual(second, key)
        self.assertEqual(ShapeKey(size=4), ShapeKey(size=4, glp_variant=None))


class TestCaptureLoop(CustomTestCase):
    """``_capture_one_stream`` on a stand-in: which captures run, in which order,
    and under which scope."""

    def _capture(self, *, record, attention=None, logits=(None,)):
        runner = _Runner()
        runner.capture_bs, runner.compile_bs = [1, 2, 4], []
        runner.captured_req_width, runner.record_nolora_graph = WIDTH, False
        runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
        runner.model_runner = SimpleNamespace(model=None, device="cpu", gpu_id=0)
        runner.attention_graph_variants = attention
        runner.attention_variant_sizes = None
        runner.logits_graph_variants = logits
        runner.record_glp_unsteered_graph = record
        captured = []

        def capture_one_shape(bs, forward, lora, label):
            # the labels a capture runs under, and the scope the model reads
            seen = mod.get_capture_logits_variant()
            captured.append((bs, label, seen, capturing_unsteered_graph()))

        runner.capture_one_shape = capture_one_shape
        runner.backend = SimpleNamespace(
            prepare_capture_forward=lambda *a, **k: contextlib.nullcontext()
        )
        with (
            mock.patch.object(
                mod,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=1, tp_group=None),
            ),
            mock.patch.object(mod, "get_available_gpu_memory", return_value=0),
        ):
            runner._capture_one_stream()
        return captured

    def test_each_shape_is_captured_with_the_edit_then_without(self):
        self.assertEqual(
            self._capture(record=True),
            [
                (4, None, None, False),
                (4, None, None, True),
                (2, None, None, False),
                (2, None, None, True),
                (1, None, None, False),
                (1, None, None, True),
            ],
        )
        self.assertFalse(capturing_unsteered_graph())

    def test_one_set_captures_as_before(self):
        self.assertEqual(
            self._capture(record=False),
            [(4, None, None, False), (2, None, None, False), (1, None, None, False)],
        )

    def test_every_other_variant_gets_both(self):
        attention = SimpleNamespace(capture_labels=("short", "long"))
        captured = self._capture(
            record=True, attention=attention, logits=("shards", "full")
        )
        expected = [
            (bs, label, logits, unsteered)
            for bs in (4, 2, 1)
            for label in ("short", "long")
            for logits in ("shards", "full")
            for unsteered in (False, True)
        ]
        self.assertEqual(captured, expected)

    def test_a_failed_capture_ends_the_scope(self):
        runner = _Runner()
        runner.capture_bs, runner.compile_bs = [1], []
        runner.captured_req_width, runner.record_nolora_graph = WIDTH, False
        runner.model_runner = SimpleNamespace(model=None, device="cpu", gpu_id=0)
        runner.attention_graph_variants = runner.attention_variant_sizes = None
        runner.record_glp_unsteered_graph = True

        def capture_one_shape(bs, forward, lora, label):
            if capturing_unsteered_graph():
                raise RuntimeError("the second capture failed")

        runner.capture_one_shape = capture_one_shape
        runner.backend = SimpleNamespace(
            prepare_capture_forward=lambda *a, **k: contextlib.nullcontext()
        )
        with (
            mock.patch.object(
                mod,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=1, tp_group=None),
            ),
            mock.patch.object(mod, "get_available_gpu_memory", return_value=0),
            self.assertRaises(RuntimeError),
        ):
            runner._capture_one_stream()
        self.assertFalse(capturing_unsteered_graph())


def _graph_runner(*, glp_alpha_per_request, record, mode=ForwardMode.TARGET_VERIFY):
    """A target DecodeCudaGraphRunner on CPU with what capture_prepare,
    capture_one_shape and load_batch read, and the alpha slot its __init__ adds
    for --glp-alpha-per-request. The backend records the keys it is given."""
    runner = _Runner()
    width = WIDTH if mode == ForwardMode.TARGET_VERIFY else 1
    runner.model_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        attn_tp_sequence_sharded=lambda num_tokens: False,
        lora_manager=None,
        runner_ids=SimpleNamespace(bind_runner_slots=lambda fb: None),
        hisparse_coordinator=None,
        canary_manager=None,
        capture_head_hooks=[],
        capture_tail_hooks=[],
        model=None,
        device="cpu",
        gpu_id=0,
    )
    runner.device = torch.device("cpu")
    runner.capture_forward_mode = mode
    runner.capture_hidden_mode = CaptureHiddenMode.FULL
    runner.captured_req_width = width
    runner.capture_bs, runner.compile_bs = [1, 2, MAX_BS], []
    runner.max_bs = MAX_BS
    runner.max_num_token = MAX_BS * width
    with get_context().override_server_args(
        glp_alpha_per_request=glp_alpha_per_request
    ):
        registry = build_decode_registry(
            device=runner.device,
            max_bs=MAX_BS,
            max_num_token=runner.max_num_token,
            seq_len_fill_value=1,
            cache_loc_dtype=torch.int64,
            share_pool=False,
        )
    runner.buffer_registry = registry
    if glp_alpha_per_request:
        runner._glp_alpha_slot = registry.register_slot(
            GraphSlot(
                "glp_alpha_rows",
                lambda _bs, tokens: (tokens,),
                torch.float32,
                axis="tokens",
                padding_policy=PaddingPolicy.ZERO,
            ),
            bind=torch.zeros(runner.max_num_token, dtype=torch.float32),
        )
    runner.buffers = SimpleNamespace(
        input_ids=registry.get_slot("input_ids").buffer,
        positions=registry.get_slot("positions").buffer,
        next_token_logits_buffer=torch.zeros(runner.max_num_token, 4),
        aux_hidden_states=None,
        rids_int=None,
        bootstrap_room_ids_int=None,
        num_token_non_padded=None,
        pp_proxy_tensors=None,
        global_num_tokens_gpu=registry.get_slot("global_num_tokens_gpu").buffer,
        global_num_tokens_for_logprob_gpu=registry.get_slot(
            "global_num_tokens_for_logprob_gpu"
        ).buffer,
        ngram_embedding_info=None,
    )
    runner.attn_backend = None
    runner.get_spec_info = lambda num_tokens, ragged_verify_layout=None: None
    runner.enable_prefill_cp = runner.ragged_verify_mode = False
    runner.require_mlp_tp_gather = runner.require_attn_tp_gather = False
    runner.pp_size = 1
    runner.deepep_adapter = SimpleNamespace(
        replay=lambda: None, capture=lambda **kwargs: None
    )
    runner.tbo_plugin = SimpleNamespace(
        capture_one_batch_size=lambda forward_batch, num_tokens: None
    )
    runner.dllm_uses_input_embeds = runner.enable_two_batch_overlap = False
    runner.dllm_input_preparation = runner.attention_graph_variants = None
    runner.attention_variant_sizes = runner._verify_logits_processor = None
    runner.record_nolora_graph = runner._restage_skip = False
    runner._skips_prefilled_inputs = False
    runner._prefilled_inputs = None
    runner._draft_metadata_glue = False
    runner._init_capture_attn_metadata = lambda attn_backend, forward_batch: None
    runner._init_replay_attn_metadata = lambda forward_batch, **kwargs: None
    runner.record_glp_unsteered_graph = record
    runner.captured_keys = []
    runner.capture_batches = []
    runner.backend = SimpleNamespace(
        prepare_capture_forward=lambda *a, **k: contextlib.nullcontext(),
        capture_one=lambda shape_key, forward_fn, **kwargs: runner.captured_keys.append(
            shape_key
        ),
    )
    prepare = runner.capture_prepare

    def capture_prepare(size, num_tokens=None):
        out = prepare(size, num_tokens=num_tokens)
        runner.capture_batches.append(out[0])
        return out

    runner.capture_prepare = capture_prepare
    return runner


@contextlib.contextmanager
def _capture_environment():
    """The collaborators of the capture that need an engine: one rank, no
    FlashInfer store, no verify scratch audit."""
    one_rank = SimpleNamespace(tp_rank=1, tp_group=None)
    no_debug = SimpleNamespace(graph=SimpleNamespace(debug_cuda_graph=False))
    with (
        mock.patch.object(mod, "get_parallel", return_value=one_rank),
        mock.patch.object(mod, "get_available_gpu_memory", return_value=0),
        mock.patch.object(mod, "get_exec", return_value=no_debug),
        mock.patch.object(mod, "enable_num_token_non_padded", return_value=False),
        mock.patch.object(mod, "audit_verify_scratch_writers", lambda *a, **k: None),
        mock.patch.object(
            mod, "maybe_flashinfer_autotune_speculative_draft", lambda *a, **k: None
        ),
        mock.patch.object(
            mod,
            "capture_with_flashinfer_replay",
            lambda runner, capture, forward_fn, post_warmup_hook: capture(),
        ),
    ):
        yield


def _batch(mode, bs, rows, any_steered, *, planned=False):
    """A served batch as load_batch reads it."""
    tokens = bs * (WIDTH if mode == ForwardMode.TARGET_VERIFY else 1)
    batch = SimpleNamespace(
        forward_mode=mode,
        batch_size=bs,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        input_ids=torch.arange(100, 100 + tokens),
        positions=torch.arange(tokens),
        input_embeds=None,
        spec_info=None,
        ragged_verify_layout=None,
        moe_verify_row_mask=None,
        glp_alpha_rows=rows,
        needs_forward_metadata_init=lambda: not planned,
    )
    if any_steered is not None:
        batch.glp_any_steered = any_steered
    return batch


class TestCaptureAndReplayKeys(CustomTestCase):
    """The runner's own capture_prepare, capture_one_shape and load_batch."""

    MODES = (ForwardMode.TARGET_VERIFY, ForwardMode.DECODE)

    def _captured(self, mode, *, glp=True, record=True):
        runner = _graph_runner(glp_alpha_per_request=glp, record=record, mode=mode)
        with _capture_environment():
            runner._capture_one_stream()
        return runner

    def test_both_captures_of_a_shape_have_their_own_key_and_batch(self):
        for mode in self.MODES:
            with self.subTest(mode=mode):
                runner = self._captured(mode)
                self.assertEqual(
                    runner.captured_keys,
                    [
                        ShapeKey(size=4),
                        ShapeKey(size=4, glp_variant=GLP_UNSTEERED_VARIANT),
                        ShapeKey(size=2),
                        ShapeKey(size=2, glp_variant=GLP_UNSTEERED_VARIANT),
                        ShapeKey(size=1),
                        ShapeKey(size=1, glp_variant=GLP_UNSTEERED_VARIANT),
                    ],
                )
                slot = runner.buffer_registry.get_slot("glp_alpha_rows").buffer
                flags = [fb.glp_any_steered for fb in runner.capture_batches]
                # the edit is recorded by the first capture of a shape only
                self.assertEqual(flags, [True, False] * 3)
                for fb in runner.capture_batches:
                    # both read the same rows of the same slot, all at 0
                    rows = fb.glp_alpha_rows
                    self.assertEqual(rows.data_ptr(), slot.data_ptr())
                    self.assertEqual(rows.tolist(), [0.0] * rows.numel())
                    # what a replay of the second set will say of its batch
                    self.assertIs(batch_is_unsteered(fb), not fb.glp_any_steered)
                self.assertFalse(capturing_unsteered_graph())

    def test_one_set_is_a_build_without_the_second(self):
        for glp, record in ((True, False), (False, False)):
            with self.subTest(glp=glp):
                mode = ForwardMode.TARGET_VERIFY
                runner = self._captured(mode, glp=glp, record=record)
                self.assertEqual(
                    runner.captured_keys,
                    [ShapeKey(size=4), ShapeKey(size=2), ShapeKey(size=1)],
                )
                self.assertEqual(
                    [fb.glp_any_steered for fb in runner.capture_batches], [glp] * 3
                )
                rows = None if not glp else _rows(3 * WIDTH)
                runner.load_batch(_batch(mode, 3, rows, False))
                self.assertEqual(runner._replay_graph_key, ShapeKey(size=4))

    def test_the_replay_key_follows_the_batch_of_each_step(self):
        for mode in self.MODES:
            with self.subTest(mode=mode):
                runner = self._captured(mode)
                tokens = 3 * runner.captured_req_width
                slot = runner.buffer_registry.get_slot("glp_alpha_rows").buffer
                plain = ShapeKey(size=4)
                second = ShapeKey(size=4, glp_variant=GLP_UNSTEERED_VARIANT)
                mixed = torch.tensor(
                    ([0.0] * runner.captured_req_width)
                    + ([2.0] * runner.captured_req_width)
                    + ([0.25] * runner.captured_req_width)
                )
                steps = (
                    # nobody steered: the stock graph
                    (_rows(tokens), False, second),
                    # one request steered beside two that are not: the edit
                    (mixed, True, plain),
                    # every request steered
                    (_rows(tokens, 2.0), True, plain),
                    # the steered requests left the batch
                    (_rows(tokens), False, second),
                    # zeros that the engine did not call unsteered
                    (_rows(tokens), True, plain),
                    (_rows(tokens), None, plain),
                    # no rows on this forward
                    (None, False, plain),
                    (_rows(tokens), False, second),
                )
                for rows, flag, expected in steps:
                    runner.load_batch(_batch(mode, 3, rows, flag))
                    key = runner._replay_graph_key
                    self.assertEqual(key, expected, (rows, flag))
                    # a graph that was captured, fed the rows of this batch
                    self.assertIn(key, runner.captured_keys)
                    if rows is not None:
                        self.assertEqual(slot[:tokens].tolist(), rows.tolist())

    def test_a_pre_planned_replay_chooses_again(self):
        for mode in self.MODES:
            with self.subTest(mode=mode):
                runner = self._captured(mode)
                tokens = 3 * runner.captured_req_width
                slot = runner.buffer_registry.get_slot("glp_alpha_rows").buffer
                second = ShapeKey(size=4, glp_variant=GLP_UNSTEERED_VARIANT)
                # the plan-time load of an unsteered batch
                runner.load_batch(_batch(mode, 3, _rows(tokens), False))
                self.assertEqual(runner._replay_graph_key, second)
                # its replay, unchanged
                again = _batch(mode, 3, _rows(tokens), False, planned=True)
                runner.load_batch(again)
                self.assertEqual(runner._replay_graph_key, second)
                # a replay that runs a steered batch reads that batch
                steered = _batch(mode, 3, _rows(tokens, 1.5), True, planned=True)
                runner.load_batch(steered)
                self.assertEqual(runner._replay_graph_key, ShapeKey(size=4))
                self.assertEqual(slot[:tokens].tolist(), [1.5] * tokens)
                # and back
                runner.load_batch(again)
                self.assertEqual(runner._replay_graph_key, second)
                self.assertEqual(slot[:tokens].tolist(), [0.0] * tokens)

    def test_can_run_graph_asks_for_the_key_it_will_replay(self):
        runner = self._captured(ForwardMode.DECODE)
        runner.disable_padding = True
        runner.require_mlp_sync = False
        runner.is_encoder_decoder = False
        asked = []
        runner.backend.can_run = lambda forward_batch, key: asked.append(key) or True
        for rows, flag in ((_rows(2), False), (_rows(2, 3.0), True)):
            batch = _batch(ForwardMode.DECODE, 2, rows, flag)
            batch.replace_embeds = batch.beam = None
            with mock.patch.object(mod, "megakernel_can_run_graph", return_value=True):
                self.assertTrue(runner.can_run_graph(batch))
        self.assertEqual(
            asked,
            [ShapeKey(size=2, glp_variant=GLP_UNSTEERED_VARIANT), ShapeKey(size=2)],
        )


if __name__ == "__main__":
    unittest.main()
