"""A request's first insert starts at the node its prefix match ended on.

SGLANG_RADIX_INSERT_RESUME_AT_LAST_NODE lets a request's later inserts start at
the node its previous insert ended on. A turn of a long conversation is mostly
its first insert, which still walked from the root to count the hits. With
SGLANG_RADIX_FIRST_INSERT_AT_MATCHED_NODE it starts at the matched node and the
path above it gets the walk's touches, priorities and hit counts.

Two real UnifiedRadixCaches (FULL + SWA, Python tree core) take the same turns on
CPU, one with the switch and one without, and must stay the same tree.
"""

import random
import unittest
from array import array

from test_swa_passed_tail_demotion import CHUNK, PAGE, SWITCHES_ON, _Engine, _tokens

from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

LATER_ONLY = {
    **SWITCHES_ON,
    "SGLANG_RADIX_INSERT_RESUME_AT_LAST_NODE": "1",
    "SGLANG_RADIX_FIRST_INSERT_AT_MATCHED_NODE": "0",
}
FIRST_TOO = {**LATER_ONLY, "SGLANG_RADIX_FIRST_INSERT_AT_MATCHED_NODE": "1"}


def _values(value):
    return value.tolist() if hasattr(value, "tolist") else value


def _snapshot(eng):
    """The whole tree and the pools as plain values. Nodes are named by their
    place, access times by their rank: the caches share the counters."""
    tree = eng.cache.tree_core
    order, stack = [], [tree.root_node]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(reversed(list(node.children.values())))
    index = {node.id: i for i, node in enumerate(order)}
    times = sorted({n.last_access_time for n in order})
    rank = {time: i for i, time in enumerate(times)}
    nodes = [
        (
            None if node.parent is None else index[node.parent.id],
            node.key.token_ids.tobytes() if node.key else b"",
            rank[node.last_access_time],
            node.hit_count,
            node.priority,
            [
                (_values(data.value), data.lock_ref)
                for data in map(node.component, tree.component_types)
            ],
        )
        for node in order
    ]
    return {
        "nodes": nodes,
        "swa_lru": [index[n.id] for n in eng.swa_lru_node_ids()],
        "leaves": sorted(index[n.id] for n in tree.evictable_device_leaves),
        "evictable": dict(tree.component_evictable_size_),
        "protected": dict(tree.component_protected_size_),
        "free_full": eng.alloc.full_attn_allocator.get_all_free_pages().tolist(),
        "free_swa": eng.alloc.swa_attn_allocator.get_all_free_pages().tolist(),
    }


def _spy_starts(tree):
    """Record the tokens skipped by every first insert that has a prefix."""
    seen = []
    start = tree._first_insert_start

    def spy(params, key, priority):
        node, offset = start(params, key, priority)
        if params.prev_prefix_len > params.inserted_len:
            seen.append(offset)
        return node, offset

    tree._first_insert_start = spy
    return seen


class TestFirstInsertAtMatchedNode(unittest.TestCase):
    def _turns(self, seed, turns, *, swa_slots, full_slots, forget_hits=False):
        """Conversations on a shared prefix take turns in both caches. Returns
        what the inserts of the cache with the switch did."""
        rng = random.Random(seed)
        engines = [
            _Engine(switches, swa_slots=swa_slots, full_slots=full_slots)
            for switches in (LATER_ONLY, FIRST_TOO)
        ]
        tree = engines[1].cache.tree_core
        starts = _spy_starts(tree)
        if forget_hits:
            tree._inc_hit_count_and_check = lambda node: False
        trunk = _tokens(rng, 2600, 0)
        history = [
            trunk + _tokens(rng, rng.randrange(1000, 9000), 100_000) for _ in range(4)
        ]
        for turn in range(turns):
            i = rng.randrange(len(history))
            past = history[i]
            if rng.random() < 0.2:  # a fork inside the conversation
                past = past[: rng.randrange(len(past) // 2, len(past))]
            prompt = past + _tokens(rng, rng.randrange(20, 5000), 200_000)
            output = _tokens(rng, rng.randrange(2, 500), 300_000)
            seen = [[], []]
            hits = [
                eng.run_turn(
                    prompt, output, lambda *_, e=eng, s=s: s.append(_snapshot(e))
                )
                for eng, s in zip(engines, seen)
            ]
            self.assertEqual(hits[1], hits[0], (seed, turn))
            for eng, s in zip(engines, seen):
                s.append(_snapshot(eng))
            self.assertEqual(len(seen[1]), len(seen[0]))
            for number, (want, got) in enumerate(zip(*seen)):
                for field in want:
                    self.assertEqual(
                        got[field], want[field], (seed, turn, number, field)
                    )
            history[i] = prompt + output
        for eng in engines:
            eng.check_conservation(self)
        return starts

    def test_same_tree_plenty_of_room(self):
        skipped = self._turns(0, 40, swa_slots=65536, full_slots=1 << 19)
        self.assertGreater(len(skipped), 20)
        self.assertGreater(min(skipped), 0)

    def test_same_tree_under_pool_pressure(self):
        for seed in (1, 2):
            with self.subTest(seed=seed):
                skipped = self._turns(seed, 40, swa_slots=8192, full_slots=1 << 16)
                self.assertTrue(any(skipped))

    def test_a_lost_hit_count_is_seen(self):
        with self.assertRaisesRegex(AssertionError, "nodes"):
            self._turns(0, 40, swa_slots=65536, full_slots=1 << 19, forget_hits=True)

    def _held_prefix(self, switches):
        """A finished request's path, as the next turn's match holds it."""
        rng = random.Random(3)
        eng = _Engine(switches, swa_slots=65536)
        prompt = _tokens(rng, 3 * CHUNK, 0)
        eng.run_turn(prompt, _tokens(rng, 2, 100_000))
        tree = eng.cache.tree_core
        node, held = tree.root_node, 0
        while node.children:
            node = next(iter(node.children.values()))
            held += len(node.key)
        key = RadixKey(array("q", prompt[:held] + _tokens(rng, PAGE, 200_000)))
        params = InsertParams(key=key, prev_prefix_len=held, resume_node=node.id)
        return tree, node, held, params

    def test_when_a_first_insert_walks_from_the_root(self):
        tree, node, held, params = self._held_prefix(FIRST_TOO)
        start = tree._first_insert_start(params, params.key, 0)
        self.assertEqual(start, (node, held))
        for tier in ("enable_hicache", "enable_external_cache_linker"):
            with self.subTest(tier=tier):
                setattr(tree, tier, True)
                start = tree._first_insert_start(params, params.key, 0)
                setattr(tree, tier, False)
                self.assertEqual(start, (tree.root_node, 0))
        params.resume_node = None
        start = tree._first_insert_start(params, params.key, 0)
        self.assertEqual(start, (tree.root_node, 0))

    def test_the_switch_needs_the_later_inserts_switch(self):
        alone = {**FIRST_TOO, "SGLANG_RADIX_INSERT_RESUME_AT_LAST_NODE": "0"}
        for switches, on in ((FIRST_TOO, True), (LATER_ONLY, False), (alone, False)):
            tree = _Engine(switches, swa_slots=4096, full_slots=1 << 13).cache.tree_core
            self.assertEqual(tree._first_insert_at_matched_node, on)


if __name__ == "__main__":
    unittest.main()
