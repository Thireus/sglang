"""Requests of different GLP strengths never share a cached prefix.

The strength is read where the request is built (managers/req.py) and named in its
``extra_key``; the prefix tree keys on it beside upstream's cache salt and media
identity. This drives the request, its key and the native tree: the same tokens at
another strength share nothing, with and without an image in the prompt, and a
request refused for its strength falls back to the stock key.
"""

import itertools
import unittest
from array import array
from unittest.mock import patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LENGTH = 64


def _request(alpha=None, *, image=None, salt=None):
    ids = array("q", range(100, 100 + LENGTH))
    items = []
    if image is not None:
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.full((1, 2), image, dtype=torch.float32),
            offsets=[(16, 31)],
        )
        item.set_pad_value()
        ids[16:32] = array("q", item.padding_sequence(16))
        items.append(item)
    params = SamplingParams(
        custom_params=None if alpha is None else {"glp_alpha": alpha}
    )
    req = Req("r", None, ids, params, cache_salt=salt)
    if items:
        req.extend_image_inputs(MultimodalInputs(mm_items=items))
    return req


def _tree(backend):
    cfg = CacheConfig(page_size=1, kv_size=1024, num_layers=1, max_context_len=128)
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device", return_value="cpu"
    ):
        cache, allocator, _ = build_fixture(cfg, tree_core_backend=backend)
    return cache, allocator


def _publish(cache, allocator, req):
    key = RadixKey.from_req(req, req.origin_input_ids)
    cache.insert(InsertParams(key=key, value=allocator.alloc(len(key))))


def _hit(cache, req):
    return match_kv_cache(req, cache).device_prefix_len


class TestGlpAlphaRadixNamespace(CustomTestCase):
    def test_another_strength_shares_nothing(self):
        strengths = (None, 0, 2, 2.25, 3.5)
        grid = itertools.product(("python", "rust"), (None, 1), (None, "team-a"))
        for backend, image, salt in grid:
            for cached in strengths:
                cache, allocator = _tree(backend)
                _publish(cache, allocator, _request(cached, image=image, salt=salt))
                for asked in strengths:
                    same = float(cached or 0) == float(asked or 0)
                    with self.subTest(
                        backend=backend,
                        image=image,
                        salt=salt,
                        cached=cached,
                        asked=asked,
                    ):
                        hit = _hit(cache, _request(asked, image=image, salt=salt))
                        self.assertEqual(hit, LENGTH if same else 0)

    def test_two_spellings_of_a_strength_share(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                cache, allocator = _tree(backend)
                _publish(cache, allocator, _request(2))
                self.assertEqual(_hit(cache, _request(2.0)), LENGTH)
                self.assertEqual(_hit(cache, _request(2.00)), LENGTH)
                self.assertEqual(_hit(cache, _request(2.01)), 0)

    def test_a_refused_strength_falls_back_to_the_stock_key(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                cache, allocator = _tree(backend)
                _publish(cache, allocator, _request(None, salt="team-a"))
                refused = _request(3.5, salt="team-a")
                self.assertEqual(_hit(cache, refused), 0)
                refused.reset_glp_alpha()
                self.assertEqual(refused.glp_alpha, 0.0)
                self.assertEqual(_hit(cache, refused), LENGTH)

    def test_the_strength_does_not_hide_a_changed_image(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                cache, allocator = _tree(backend)
                _publish(cache, allocator, _request(2, image=1))
                self.assertEqual(_hit(cache, _request(2, image=1)), LENGTH)
                self.assertLessEqual(_hit(cache, _request(2, image=2)), 16)


if __name__ == "__main__":
    unittest.main()
