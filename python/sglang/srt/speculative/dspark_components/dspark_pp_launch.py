"""The launch DSpark supports under pipeline parallelism, and nothing else.

Under ``SGLANG_ENABLE_PP_SPEC`` the last stage drafts for the next round and the
chain rides the output ring to every stage (scheduler_pp_dspark.py). That flow is
written for DeepSeek-V4.1, whose draft reads layers that sit on the last stage,
with static verify on the non-overlap schedule. Everything else keeps its refusal,
and this module names the one that stopped a launch.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Sequence

from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.environ import envs
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# Graph folds written for the single-stage step: each moves work into a graph the
# relayed verify does not have (the verify epilogue, the draft graph's tail). The
# mid fold now also writes the verify ids straight into the target verify graph's
# input slot (upstream #50049), a step the relayed round was never checked with.
# (TARGET_METADATA_EARLY, DSPARK_DEFER_CONTEXT_KV and SAMPLING_ACCEPT_GRAPH went
# upstream: only the NVIDIA megakernel plugin runs those paths.)
_SINGLE_STAGE_FOLDS = (
    "SGLANG_OPT_DSV41_DSPARK_POST_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE",
    "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
)


def pp_dspark_relay_enabled(*, pp_size: int, spec_algorithm: Optional[str]) -> bool:
    """The relayed DSpark flow, as a launch sees it; False on every other launch."""
    return (
        envs.SGLANG_ENABLE_PP_SPEC.get()
        and pp_size > 1
        and spec_algorithm is not None
        and str(spec_algorithm).upper() == "DSPARK"
    )


def target_layers_off_last_stage(
    target_layer_ids: Sequence[int], num_layers: int, pp_size: int
) -> list[int]:
    """Target layers the draft reads that the last stage does not hold."""
    start, end = get_pp_indices(num_layers, pp_size - 1, pp_size)
    return [i for i in target_layer_ids if not start <= i < end]


def pp_dspark_refusal(cfg: Any, hf_config: Any) -> Optional[str]:
    """Why this launch cannot run the relayed DSpark flow, or None."""
    if getattr(hf_config, "model_type", None) != "deepseek_v41":
        return f"it serves DeepSeek-V4.1 only, not {hf_config.model_type!r}"
    if cfg.attn_dp_size > 1 or cfg.attn_cp_size > 1:
        return "every stage must see the same batch, so no attention DP or CP"
    if read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
        return "it needs SGLANG_RAGGED_VERIFY_MODE=static"
    if not cfg.disable_overlap_schedule:
        return "it needs --disable-overlap-schedule"
    if cfg.speculative_adaptive:
        return "--speculative-adaptive changes the block size at runtime"
    if cfg.enable_mixed_chunk:
        return "--enable-mixed-chunk mixes decode rows into a prefill forward"
    if cfg.enable_watermark:
        return "--enable-watermark is not wired through the relay"
    if cfg.enable_lora or (cfg.enable_lora is None and cfg.lora_paths):
        return "LoRA adds graph variants the plain and verify families do not carry"
    text_config = getattr(hf_config, "text_config", hf_config)
    target_layer_ids = getattr(text_config, "dspark_target_layer_ids", None)
    if not target_layer_ids:
        return "the checkpoint names no dspark_target_layer_ids"
    off_stage = target_layers_off_last_stage(
        target_layer_ids, int(text_config.num_hidden_layers), int(cfg.pp_size)
    )
    if off_stage:
        return (
            f"the draft reads target layers {off_stage}, which are not on the last "
            "stage; move the split so that stage starts at or before them"
        )
    if not envs.SGLANG_DSPARK_EMBED_IN_GRAPH.get():
        # The target's table is not on the last stage; the draft embeds on its own.
        return "it needs SGLANG_DSPARK_EMBED_IN_GRAPH on"
    embed = envs.SGLANG_PP_DSPARK_EMBED.get()
    if embed not in ("host", "gpu"):
        return f"SGLANG_PP_DSPARK_EMBED must be host or gpu, got {embed!r}"
    switch = envs.SGLANG_PP_DSPARK_SWITCH.get()
    if switch not in ("auto", "on", "off"):
        return f"SGLANG_PP_DSPARK_SWITCH must be auto, on or off, got {switch!r}"
    survival = float(envs.SGLANG_PP_DSPARK_VERIFY_SURVIVAL.get() or 0.0)
    if not 0.0 <= survival <= 1.0:
        return f"SGLANG_PP_DSPARK_VERIFY_SURVIVAL is 0 (off) to 1, got {survival}"
    if survival > 0.0 and envs.SGLANG_SIMULATE_ACC_LEN.get() > 0:
        # A simulated length would commit rows the scheduled verify skipped.
        return (
            "SGLANG_PP_DSPARK_VERIFY_SURVIVAL does not run with SGLANG_SIMULATE_ACC_LEN"
        )
    if survival > 0.0 and envs.SGLANG_DSPARK_USE_ONLINE_ESTIMATOR.get():
        # The schedule reads the draft's trained confidence head, which that
        # switch leaves out of the draft.
        return (
            "SGLANG_PP_DSPARK_VERIFY_SURVIVAL does not run with "
            "SGLANG_DSPARK_USE_ONLINE_ESTIMATOR"
        )
    if envs.SGLANG_PP_DSPARK_FORCED_TEXT.get():
        from sglang.srt.speculative.dspark_components.dspark_pp_forced import (
            forced_text_refusal,
        )

        refusal = forced_text_refusal(cfg)
        if refusal is not None:
            return refusal
    if envs.SGLANG_PP_DSPARK_SPLIT_ROUND.get():
        return split_round_refusal(cfg)
    return None


def split_round_refusal(cfg: Any) -> Optional[str]:
    """Why SGLANG_PP_DSPARK_SPLIT_ROUND cannot split this launch's rounds, or None."""
    if int(cfg.pp_size) % 2 == 0:
        # The split keeps the last stage's order of output send, then receive,
        # which is the order of an even rank only (the parity of the exchange).
        return "SGLANG_PP_DSPARK_SPLIT_ROUND needs an odd --pp-size"
    if cfg.pp_async_batch_depth > 0:
        return "SGLANG_PP_DSPARK_SPLIT_ROUND needs --pp-async-batch-depth 0"
    if cfg.enable_unified_memory:
        # The pool's record of a forward covers the whole round.
        return "SGLANG_PP_DSPARK_SPLIT_ROUND does not run with --enable-unified-memory"
    if cfg.enable_unified_cache_external_linker:
        return (
            "SGLANG_PP_DSPARK_SPLIT_ROUND does not run with "
            "--enable-unified-cache-external-linker"
        )
    return None


def resolve_single_stage_folds_off() -> list[str]:
    """Turn the single-stage folds off for this process; returns those it changed."""
    changed = []
    for name in _SINGLE_STAGE_FOLDS:
        field = getattr(envs, name)
        if field.get():
            field.set(False)
            changed.append(name)
    return changed


def validate_pp_dspark_launch(server_args: ServerArgs) -> None:
    """Refuse an unsupported relayed launch by name, and resolve what it cannot use."""
    from sglang.srt.arg_groups.model_override_base import (
        model_config_of,
        resolving_view,
    )

    cfg = resolving_view(server_args)
    refusal = pp_dspark_refusal(cfg, model_config_of(server_args).hf_config)
    if refusal is not None:
        raise ValueError(f"DSpark under SGLANG_ENABLE_PP_SPEC: {refusal}.")
    changed = resolve_single_stage_folds_off()
    if changed:
        logger.warning(
            "DSpark under SGLANG_ENABLE_PP_SPEC runs its verify and accept outside "
            "the single-stage folds; turned off: %s",
            ", ".join(changed),
        )


class _StageWithoutDraft:
    """What DSparkWorkerV2._publish_draft_weight_update_restriction reads on a stage
    that holds no draft."""

    _hosts_draft = False
    _draft_weight_update_error: Optional[str] = None

    def __init__(self, model_runner: Any) -> None:
        self.model_runner = model_runner


def join_draft_weight_update_restriction(target_worker: Any) -> Optional[str]:
    """A non-last stage's part in the broadcast the last stage's DSpark worker makes.

    Under the relayed flow only the last stage builds a DSparkWorkerV2 (the
    scheduler's SGLANG_ENABLE_PP_SPEC branch). Its ``__init__`` broadcasts the draft's
    weight-update restriction from the last stage over the PP group, which upstream
    pairs with the early return of the worker every other stage builds. Without a
    partner the other stages go on to the KV pool sizing's all-reduce over the world
    group while the last stage waits in the broadcast, and the launch hangs. Called
    where the worker would have been built, this runs the worker's own non-last-stage
    half, so both halves stay one call and every stage refuses the same online weight
    updates. Returns the restriction (None when there is none).
    """
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
        DSparkWorkerV2,
    )

    stage = _StageWithoutDraft(target_worker.model_runner)
    DSparkWorkerV2._publish_draft_weight_update_restriction(stage)
    return stage._draft_weight_update_error
