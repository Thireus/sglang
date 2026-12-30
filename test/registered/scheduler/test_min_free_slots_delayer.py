import itertools
import unittest

from sglang.srt.managers.min_free_slots_delayer import (
    MAX_FITTING_HOLD_ROUNDS,
    MinFreeSlotsDelayer,
    read_pp_min_free_slots,
    resolve_fitting_hold_rounds,
    resolve_min_free_slots,
    resolve_min_free_slots_rule,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestResolveMinFreeSlotsRule(unittest.TestCase):
    """SGLANG_PP_DSPARK_MIN_FREE_SLOTS under pipeline parallelism (pp_value).

    The second argument is the scheduler's admission cap: under pipeline
    parallelism the micro-batch size (9 of 27 running in production)."""

    PP = dict(pp_size=3)

    def test_unset_is_the_stock_rule(self):
        for user_value, cap, dflash, pp in itertools.product(
            (None, 0, 1, 2, 3, 16), (0, 7, 8, 9, 27, 512), (False, True), (1, 3)
        ):
            threshold, why = resolve_min_free_slots_rule(
                user_value, cap, is_dflash_family=dflash, pp_size=pp
            )
            self.assertEqual(
                threshold,
                resolve_min_free_slots(user_value, cap, is_dflash_family=dflash),
            )
            self.assertNotIn("SGLANG_PP_DSPARK_MIN_FREE_SLOTS", why)

    def test_unset_dspark_pipeline_holds_for_two(self):
        # The default is sized to the admission cap of 9, not to the 27 running.
        threshold, why = resolve_min_free_slots_rule(
            None, 9, is_dflash_family=True, **self.PP
        )
        self.assertEqual(threshold, 2)
        self.assertIn("DFlash-family default", why)
        self.assertIn("(9 + 5) // 6", why)

    def test_one_or_less_turns_the_hold_off(self):
        for value in (1, 0, -1):
            threshold, why = resolve_min_free_slots_rule(
                None, 9, is_dflash_family=True, pp_value=value, **self.PP
            )
            self.assertIsNone(threshold)
            self.assertIn(f"SGLANG_PP_DSPARK_MIN_FREE_SLOTS={value}", why)
            self.assertIn("stock: 2", why)

    def test_value_counts_against_the_admission_cap(self):
        for value, expected in ((2, 2), (3, 3), (9, 9), (12, 9)):
            threshold, _ = resolve_min_free_slots_rule(
                None, 9, is_dflash_family=True, pp_value=value, **self.PP
            )
            self.assertEqual(threshold, expected)

    def test_ignored_without_the_pipeline_or_dflash_family(self):
        for cap, kwargs in (
            (27, dict(is_dflash_family=True, pp_size=1)),
            (9, dict(is_dflash_family=False, **self.PP)),
        ):
            threshold, why = resolve_min_free_slots_rule(
                None, cap, pp_value=1, **kwargs
            )
            self.assertEqual(
                threshold,
                resolve_min_free_slots(None, cap, kwargs["is_dflash_family"]),
            )
            self.assertIn("ignored", why)


class TestPipelineDefaultOverAllRunning(unittest.TestCase):
    """The DFlash-family default under pipeline parallelism, given the
    scheduler's limit on all running requests (running_cap)."""

    def test_production_shape_holds_for_four(self):
        # 27 running over 3 micro-batches of 9: min(4, max(2, (27 + 5) // 6)).
        threshold, why = resolve_min_free_slots_rule(
            None, 9, is_dflash_family=True, pp_size=3, running_cap=27
        )
        self.assertEqual(threshold, 4)
        self.assertIn("under pipeline parallelism", why)
        self.assertIn("(27 + 5) // 6", why)
        self.assertIn("micro-batch of 9", why)

    def test_values_over_the_running_cap(self):
        for running_cap, cap, expected in (
            (27, 9, 4),
            (16, 8, 3),
            (24, 8, 4),
            (12, 4, 2),
            # 4 of a micro-batch of 4 would never be met: the stock rule (off).
            (24, 4, None),
            # Under 8 running: no default, as the stock rule.
            (7, 7, None),
        ):
            threshold, _ = resolve_min_free_slots_rule(
                None, cap, is_dflash_family=True, pp_size=3, running_cap=running_cap
            )
            self.assertEqual(threshold, expected, (running_cap, cap))

    def test_unchanged_without_the_pipeline_or_dflash_family(self):
        for cap, kwargs in (
            (9, dict(is_dflash_family=True, pp_size=1)),
            (27, dict(is_dflash_family=True, pp_size=1)),
            (9, dict(is_dflash_family=False, pp_size=3)),
        ):
            threshold, why = resolve_min_free_slots_rule(
                None, cap, running_cap=27, **kwargs
            )
            self.assertEqual(
                threshold,
                resolve_min_free_slots(None, cap, kwargs["is_dflash_family"]),
            )
            self.assertNotIn("under pipeline parallelism", why)

    def test_the_switch_still_replaces_it(self):
        for value, expected in ((1, None), (2, 2), (3, 3), (12, 9)):
            threshold, why = resolve_min_free_slots_rule(
                None,
                9,
                is_dflash_family=True,
                pp_size=3,
                pp_value=value,
                running_cap=27,
            )
            self.assertEqual(threshold, expected, value)
            self.assertIn(f"SGLANG_PP_DSPARK_MIN_FREE_SLOTS={value}", why)
            self.assertIn("stock: 4", why)


class TestReadPpMinFreeSlots(unittest.TestCase):
    """The switch as the launch environment gives it."""

    NAME = "SGLANG_PP_DSPARK_MIN_FREE_SLOTS"

    def test_unset_is_none(self):
        self.assertIsNone(read_pp_min_free_slots({}))
        self.assertIsNone(read_pp_min_free_slots({"OTHER": "off"}))

    def test_whole_numbers_are_read(self):
        for raw, value in (
            ("-1", -1),
            ("0", 0),
            ("1", 1),
            ("2", 2),
            ("9", 9),
            ("10", 10),
            ("+2", 2),
            (" 2 ", 2),
        ):
            self.assertEqual(read_pp_min_free_slots({self.NAME: raw}), value, raw)

    def test_anything_else_stops_the_launch(self):
        for raw in ("off", "", " ", "2.5", "1e3", "two", "0x2", "1_0", "2 3", "None"):
            with self.assertRaises(ValueError, msg=repr(raw)) as ctx:
                read_pp_min_free_slots({self.NAME: raw})
            text = str(ctx.exception)
            self.assertIn(f"{self.NAME}={raw!r}", text)
            self.assertIn("not a whole number", text)
            self.assertIn("1 or less", text)
            self.assertIn("N >= 2", text)

    def test_boundaries_resolve_as_documented(self):
        pp = dict(is_dflash_family=True, pp_size=3)
        for raw, expected in (
            ("-1", None),
            ("0", None),
            ("1", None),
            ("2", 2),
            ("9", 9),
            ("10", 9),
        ):
            value = read_pp_min_free_slots({self.NAME: raw})
            threshold, why = resolve_min_free_slots_rule(None, 9, pp_value=value, **pp)
            self.assertEqual(threshold, expected, raw)
            self.assertEqual("capped" in why, value > 9, why)


class TestMinFreeSlotsDelayer(unittest.TestCase):
    def test_delays_below_threshold(self):
        delayer = MinFreeSlotsDelayer(min_free_slots=4)
        self.assertTrue(
            delayer.should_delay(
                running_bs=100, num_allocatable_reqs=2, num_waiting_reqs=3
            )
        )

    def test_no_delay_at_or_above_threshold(self):
        delayer = MinFreeSlotsDelayer(min_free_slots=4)
        self.assertFalse(
            delayer.should_delay(
                running_bs=100, num_allocatable_reqs=4, num_waiting_reqs=3
            )
        )
        self.assertFalse(
            delayer.should_delay(
                running_bs=100, num_allocatable_reqs=8, num_waiting_reqs=3
            )
        )

    def test_pipeline_holds_fitting_requests_until_the_slots_are_free(self):
        for pp_rounds, held in ((-1, 50), (0, 0), (5, 5)):
            delayer = MinFreeSlotsDelayer(
                min_free_slots=4,
                max_fitting_hold_rounds=resolve_fitting_hold_rounds(True, 3, pp_rounds),
            )
            rounds = 0
            while rounds < 50 and delayer.should_delay(
                running_bs=7, num_allocatable_reqs=2, num_waiting_reqs=1
            ):
                rounds += 1
            self.assertEqual(rounds, held)
        for dflash, pp in ((True, 1), (False, 3)):
            self.assertEqual(
                resolve_fitting_hold_rounds(dflash, pp, -1), MAX_FITTING_HOLD_ROUNDS
            )

    def test_no_delay_when_idle(self):
        # Nothing running: no decode batch to protect, prefill at once.
        delayer = MinFreeSlotsDelayer(min_free_slots=4)
        self.assertFalse(
            delayer.should_delay(
                running_bs=0, num_allocatable_reqs=0, num_waiting_reqs=3
            )
        )


if __name__ == "__main__":
    unittest.main()
