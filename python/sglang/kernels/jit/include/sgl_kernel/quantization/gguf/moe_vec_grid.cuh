// SPDX-License-Identifier: MIT
//
// The grid of a GGUF MoE vector kernel whose CTAs can walk several jobs of the same size.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace gguf {

/// \brief CTAs for `jobs` equal jobs of `threads` threads each. One a job, except where the jobs are up
/// to a quarter more than the CTAs the GPU holds at once: the few left over would start when the first
/// CTAs end and take as long again on a GPU that is mostly idle, so every CTA takes two jobs instead.
/// \param ctas The most CTAs when the caller names it; 0: by the GPU `device`.
inline int64_t moe_vec_grid(const int64_t jobs, const int64_t threads, const int64_t ctas, const int device) {
  using namespace host;
  if (ctas > 0) {
    return std::min(ctas, jobs);
  }
  int processors = 0, resident_threads = 0;
  RuntimeDeviceCheck(::cudaDeviceGetAttribute(&processors, ::cudaDevAttrMultiProcessorCount, device));
  RuntimeDeviceCheck(::cudaDeviceGetAttribute(&resident_threads, ::cudaDevAttrMaxThreadsPerMultiProcessor, device));
  const int64_t resident = static_cast<int64_t>(processors) * (resident_threads / threads);
  return jobs > resident && jobs <= resident + resident / 4 ? (jobs + 1) / 2 : jobs;
}

}  // namespace gguf
}  // namespace sglang
