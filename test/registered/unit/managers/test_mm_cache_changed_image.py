"""Two requests with different images at the same position never share the image's
cached prefix, whatever the span length.

The fork kept this with its own switch (SGLANG_MM_CACHE_NAMESPACE_SHORT_SPANS_ONLY)
until upstream's media keying took its place: a span that holds a full cycle of the
image's sentinels is told apart by its tokens, any other names its image in the
request's cache namespace. This drives upstream's request binding and the native
prefix tree as a DeepSeek-V4.1 launch does (no page proof, no media prefix tree),
for spans from one token up, on and off a page boundary.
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

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LENGTH = 96
SPANS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33)
STARTS = (16, 13, 31, 32)
# DeepSeek-V4.1 gets no page proof (Scheduler._mm_cache_proof_page_size is 0 for
# it); 16 is the page of an architecture that does.
BIND_PAGES = (0, 16)


def _image(value, start, size):
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=torch.full((1, 2), value, dtype=torch.float32),
        offsets=[(start, start + size - 1)],
    )
    item.set_pad_value()
    return item


def _request(items, *, salt="team-a", bind_page=0, tail=11):
    ids = array("q", [11]) * LENGTH
    ids[LENGTH - 8 :] = array("q", [tail]) * 8
    for item in items:
        for start, end in item.offsets:
            ids[start : end + 1] = array("q", item.padding_sequence(end - start + 1))
    req = Req("r", None, ids, SamplingParams(), cache_salt=salt)
    req.extend_image_inputs(MultimodalInputs(mm_items=items), cache_page_size=bind_page)
    return req


def _tree(page, backend):
    cfg = CacheConfig(page_size=page, kv_size=1024, num_layers=1, max_context_len=128)
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device", return_value="cpu"
    ):
        cache, allocator, _ = build_fixture(cfg, tree_core_backend=backend)
    return cache, allocator


def _publish(cache, allocator, req):
    key = RadixKey.from_req(req, req.origin_input_ids)
    cache.insert(InsertParams(key=key, value=allocator.alloc(len(key))))


class TestChangedImageNeverSharesItsPrefix(CustomTestCase):
    def test_a_changed_image_stops_the_match_at_its_first_token(self):
        grid = itertools.product(("python", "rust"), (1, 16), BIND_PAGES, STARTS, SPANS)
        for backend, page, bind_page, start, size in grid:
            with self.subTest(
                backend=backend, page=page, bind=bind_page, start=start, size=size
            ):
                cache, allocator = _tree(page, backend)
                _publish(
                    cache,
                    allocator,
                    _request([_image(1, start, size)], bind_page=bind_page),
                )
                # The same request again finds all of it: the tree does cache.
                same = _request([_image(1, start, size)], bind_page=bind_page)
                self.assertEqual(
                    match_kv_cache(same, cache).device_prefix_len,
                    LENGTH,
                )
                changed = _request([_image(2, start, size)], bind_page=bind_page)
                hit = match_kv_cache(changed, cache).device_prefix_len
                self.assertLessEqual(hit, start)

    def test_a_changed_second_image_stops_the_match_at_its_first_token(self):
        grid = itertools.product(("python", "rust"), (1, 16), BIND_PAGES, SPANS, SPANS)
        for backend, page, bind_page, first_size, size in grid:
            start = 16 + first_size + 5
            if start + size > LENGTH - 8 or (first_size, size) not in _PAIRS:
                continue
            with self.subTest(
                backend=backend, page=page, bind=bind_page, first=first_size, size=size
            ):
                cache, allocator = _tree(page, backend)
                lead = lambda: _image(1, 16, first_size)  # noqa: E731
                _publish(
                    cache,
                    allocator,
                    _request([lead(), _image(2, start, size)], bind_page=bind_page),
                )
                changed = _request(
                    [lead(), _image(3, start, size)], bind_page=bind_page
                )
                self.assertLessEqual(
                    match_kv_cache(changed, cache).device_prefix_len, start
                )

    def test_text_after_a_changed_image_is_not_shared_either(self):
        """Not even a page past the image: equal text after it is other KV."""
        for backend, size in itertools.product(("python", "rust"), SPANS):
            with self.subTest(backend=backend, size=size):
                cache, allocator = _tree(1, backend)
                _publish(cache, allocator, _request([_image(1, 16, size)]))
                changed = _request([_image(2, 16, size)], tail=12)
                self.assertLessEqual(
                    match_kv_cache(changed, cache).device_prefix_len, 16
                )

    def test_another_callers_salt_shares_nothing(self):
        for backend, size in itertools.product(("python", "rust"), (1, 4, 16)):
            with self.subTest(backend=backend, size=size):
                cache, allocator = _tree(1, backend)
                _publish(cache, allocator, _request([_image(1, 16, size)]))
                other = _request([_image(1, 16, size)], salt="team-b")
                self.assertEqual(match_kv_cache(other, cache).device_prefix_len, 0)


# A short span before or after a full one, and two of each kind.
_PAIRS = {(1, 1), (1, 4), (4, 1), (3, 16), (16, 3), (4, 4), (16, 16), (5, 2), (2, 9)}


if __name__ == "__main__":
    unittest.main()
