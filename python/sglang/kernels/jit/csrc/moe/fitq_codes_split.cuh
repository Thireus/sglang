// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the rotation and the 8-bit activations with one scale a vector).
//
// A decode batch's route split and the activations of the gate/up projection in ONE launch, for a layer
// with cold experts in FITQ's codes: block 0 does what gguf_moe_split_align (or gguf_moe_split) does, a
// block a token and kind of row does what fitq_codes_input_rows does. The latter leaves out the rows no
// route of their kind reads; here a row's block looks its token's routes up by itself, and makes both
// kinds of rows of every token that has a cold route.
// Built with silu_and_mul_clamp's fast-math flags, as the launch it stands for.
#pragma once

#include "fitq_codes_act.cuh"
#include "gguf_moe_split.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {
namespace fitq {

// The arguments of gguf_moe_split_align_kernel; block 0: hot_ids and cold_ids alone.
struct SplitArgs {
  const int32_t* __restrict__ ids;
  const int32_t* __restrict__ remap_hot;
  const int32_t* __restrict__ remap_cold;
  int32_t* __restrict__ hot_ids;
  int32_t* cold_ids;
  int32_t* __restrict__ sorted_ids;
  int32_t* __restrict__ expert_ids;
  int32_t* __restrict__ num_post_padded;
  int numel, entries, num_cold, block, sorted_capacity, block_capacity;

  // The cold expert of route i, negative for one that is not cold; entry: its place in both tables.
  __device__ __forceinline__ int32_t cold(const int i, uint32_t& entry) const {
    const uint32_t shifted = (uint32_t)ids[i] + 1u;
    entry = shifted < (uint32_t)entries ? shifted : 0u;
    return remap_cold[entry];
  }
};

// The threads of a block of `warps` warps cover `num_cold` experts and a row of k columns.
inline int split_warps(const int64_t num_cold, const int64_t k) {
  const int64_t threads = std::max(num_cold, k / 32);
  return threads <= 256 ? 8 : threads <= 512 ? 16 : 32;
}

// The split by one block of at least num_cold threads, 32 warps at most: gguf_moe_split_align_kernel's
// steps, which the test compares, with its three tables in `shared` (two words a thread, one a warp).
static __device__ __forceinline__ void split_routes(const SplitArgs& s, int32_t* __restrict__ shared) {
  const int threads = blockDim.y * 32;
  const int tid = threadIdx.y * 32 + threadIdx.x;
  const int lane = threadIdx.x, warp = threadIdx.y;
  int32_t* count = shared;                // routes of each cold expert, then its group's cursor
  int32_t* first = shared + threads;      // the first column of each cold expert's group
  int32_t* warp_total = first + threads;  // a warp's padded counts
  if (s.block > 0) {
    count[tid] = 0;
    for (int c = tid; c < s.sorted_capacity; c += threads) {
      s.sorted_ids[c] = s.numel;  // padding: an id past the routes
    }
    for (int b = tid; b < s.block_capacity; b += threads) {
      s.expert_ids[b] = -1;
    }
    __syncthreads();
  }
  for (int i = tid; i < s.numel; i += threads) {
    uint32_t entry;
    const int32_t cold = s.cold(i, entry);
    s.hot_ids[i] = s.remap_hot[entry];
    s.cold_ids[i] = cold;
    if (s.block > 0 && cold >= 0 && cold < s.num_cold) {
      atomicAdd(&count[cold], 1);
    }
  }
  if (s.block == 0) {
    return;
  }
  __syncthreads();
  // thread e: cold expert e's routes padded to whole blocks (0 for a thread past the cold experts)
  const int mine = (count[tid] + s.block - 1) / s.block * s.block;
  count[tid] = 0;
  int inclusive = mine;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int below = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) {
      inclusive += below;
    }
  }
  if (lane == 31) {
    warp_total[warp] = inclusive;
  }
  __syncthreads();
  int before = lane < warp ? warp_total[lane] : 0;  // a lane an earlier warp
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    before += __shfl_xor_sync(0xffffffffu, before, offset);
  }
  const int start = before + inclusive - mine;
  first[tid] = start;
  if (tid == threads - 1) {
    s.num_post_padded[0] = before + inclusive;
  }
  for (int b = start / s.block; b < (start + mine) / s.block && b < s.block_capacity; ++b) {
    s.expert_ids[b] = tid;
  }
  __syncthreads();
  for (int i = tid; i < s.numel; i += threads) {
    const int32_t cold = s.cold_ids[i];  // this thread wrote it above
    if (cold >= 0 && cold < s.num_cold) {
      const int column = first[cold] + atomicAdd(&count[cold], 1);
      if (column < s.sorted_capacity) {
        s.sorted_ids[column] = i;
      }
    }
  }
}

// grid (1 + tokens rotated rows + (q8 not null) as many Q8_1 rows), block (32, split_warps). shared:
// codes_input_row's words, or the split's.
template <int kBlock>
__global__ void fitq_codes_split_rows_kernel(
    const SplitArgs split,
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ in_signs,
    const ActRows out,
    int32_t* __restrict__ q8,
    const int tokens,
    const int top_k,
    const int k,
    const int q8_stride) {
  extern __shared__ __align__(16) float shared[];
  if (blockIdx.x == 0) {
    split_routes(split, (int32_t*)shared);
    return;
  }
  const int at = blockIdx.x - 1;
  const bool rotated = at < tokens;
  const int64_t row = rotated ? at : at - tokens;
  const int u = threadIdx.y * 32 + threadIdx.x;
  Run run = {};
  uint32_t signs = 0;
  if (u < k / 32) {
    run.load(x + row * k + 32 * u);
    if (rotated) {
      signs = in_signs[u];
    }
  }
  bool wanted = false;
  for (int r = 0; r < top_k; ++r) {
    uint32_t entry;
    wanted |= split.cold(row * top_k + r, entry) >= 0;
  }
  if (!wanted) {
    return;
  }
  if (rotated) {
    codes_input_row<kBlock>(run, signs, out, row, k, shared);
  } else {
    q8_1_input_row(run, q8 + row * q8_stride, k);
  }
}

}  // namespace fitq

/// \brief The route split of a decode batch, and FitqCodesAct::input_rows' rows of every token.
/// \param ids to num_post_padded, num_cold, block: as gguf_moe_split_align takes them; block 0: as
///        gguf_moe_split, sorted_ids to num_post_padded are not looked at.
/// \param input bf16 [tokens, hidden], the routes a whole number a token; w13: a gate/up tensor of code
///        `type`, whose first matrix has the in signs of every gate and up matrix of the layer; dim: the
///        rows of a gate matrix; rotation: the columns their input rotation ties together.
/// \param values, scale, sum, quantized: input_rows' outputs (quantized: when `with_q8`). The rows of a
///        token without a cold route are not written.
inline void fitq_codes_split_rows(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView remap_hot,
    tvm::ffi::TensorView remap_cold,
    tvm::ffi::TensorView hot_ids,
    tvm::ffi::TensorView cold_ids,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_post_padded,
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView sum,
    tvm::ffi::TensorView quantized,
    int64_t num_cold,
    int64_t block,
    int64_t type,
    int64_t dim,
    int64_t rotation,
    int64_t with_q8) {
  using namespace host;
  constexpr int64_t kMax = fitq_groups_detail::kMaxIndex;
  auto device = SymbolicDevice{};
  auto routes = SymbolicSize{"routes"};
  auto entries = SymbolicSize{"entries"};
  auto tokens = SymbolicSize{"tokens"};
  auto columns = SymbolicSize{"hidden"};
  auto experts = SymbolicSize{"experts"};
  TensorMatcher({routes}).with_dtype<int32_t>().template with_device<kDLGPU>(device).verify(ids);
  TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(hot_ids);
  TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(cold_ids);
  TensorMatcher({entries}).with_dtype<int32_t>().with_device(device).verify(remap_hot);
  TensorMatcher({entries}).with_dtype<int32_t>().with_device(device).verify(remap_cold);
  TensorMatcher({tokens, columns}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(input);
  const int64_t numel = routes.unwrap(), rows = tokens.unwrap(), k = columns.unwrap();
  const auto places = fitq_groups_detail::places_of(type, dim, k);
  TensorMatcher({experts, 2 * dim, places.bytes / dim}).with_dtype<uint8_t>().with_device(device).verify(w13);
  CHECK_HOST(experts.unwrap() > 0 && fitq::aligned(w13.data_ptr()));
  CHECK_HOST(fitq_groups_detail::rotates(rotation, k))
      << "FITQ kernels: an input rotation of " << rotation << " of " << k << " columns";
  CHECK_HOST(k / 32 <= kSplitAlignThreads) << "FITQ split: rows of " << k << " columns";
  const auto out = FitqCodesAct<0>::rows_of(values, scale, sum, device, rows, k);
  const int64_t stride = (k + 511) / 512 * 512 / 32 * 9;
  if (with_q8 != 0) {
    TensorMatcher({tokens, stride}).with_dtype<int32_t>().with_device(device).verify(quantized);
  }
  CHECK_HOST(rows > 0 && rows <= 65535 && numel % rows == 0 && numel <= kMax);
  CHECK_HOST(entries.unwrap() >= 1 && entries.unwrap() <= kMax);
  CHECK_HOST(block >= 0 && block <= 1024 && (block == 0 || numel <= kMax / block));
  int64_t capacity = 0, block_capacity = 0;
  if (block > 0) {
    CHECK_HOST(num_cold >= 1 && num_cold <= kSplitAlignMaxExperts) << "one scan thread per cold expert";
    auto padded = SymbolicSize{"sorted_capacity"};
    auto blocks = SymbolicSize{"block_capacity"};
    TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_post_padded);
    capacity = padded.unwrap();
    block_capacity = blocks.unwrap();
    // every group padded to whole blocks: at most a block a route, at most block - 1 columns an expert
    const int64_t needed = std::min(numel * block, numel + num_cold * (block - 1));
    CHECK_HOST(capacity >= needed && capacity <= kMax);
    CHECK_HOST(block_capacity * block >= needed && block_capacity <= kMax);
  }
  const fitq::SplitArgs split{
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const int32_t*>(remap_hot.data_ptr()),
      static_cast<const int32_t*>(remap_cold.data_ptr()),
      static_cast<int32_t*>(hot_ids.data_ptr()),
      static_cast<int32_t*>(cold_ids.data_ptr()),
      block > 0 ? static_cast<int32_t*>(sorted_ids.data_ptr()) : nullptr,
      block > 0 ? static_cast<int32_t*>(expert_ids.data_ptr()) : nullptr,
      block > 0 ? static_cast<int32_t*>(num_post_padded.data_ptr()) : nullptr,
      static_cast<int>(numel),
      static_cast<int>(entries.unwrap()),
      static_cast<int>(num_cold),
      static_cast<int>(block),
      static_cast<int>(capacity),
      static_cast<int>(block_capacity)};
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const dim3 grid(static_cast<unsigned>(1 + (with_q8 != 0 ? 2 : 1) * rows));
  const int warps = fitq::split_warps(block > 0 ? num_cold : 0, k);
  // codes_input_row: k values and two words a warp; the split: two words a thread and one a warp
  const int bytes = 4 * static_cast<int>(std::max<int64_t>(k + 2 * warps, 65 * warps));
  const auto launch = [&](auto kernel) {
    kernel<<<grid, dim3(32, warps), bytes, stream>>>(
        split,
        static_cast<const uint16_t*>(input.data_ptr()),
        reinterpret_cast<const uint32_t*>(static_cast<const char*>(w13.data_ptr()) + places.in_signs),
        out,
        static_cast<int32_t*>(quantized.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(numel / rows),
        static_cast<int>(k),
        static_cast<int>(stride));
    CHECK_CUDA(cudaGetLastError());
  };
  switch (rotation) {
    case 128:
      return launch(fitq::fitq_codes_split_rows_kernel<128>);
    case 256:
      return launch(fitq::fitq_codes_split_rows_kernel<256>);
    case 512:
      return launch(fitq::fitq_codes_split_rows_kernel<512>);
    default:
      return launch(fitq::fitq_codes_split_rows_kernel<1024>);
  }
}

}  // namespace sglang
