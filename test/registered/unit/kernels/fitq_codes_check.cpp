// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake
// (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0, Copyright 2026
// Morrowmake.
//
// The table of FITQ 2.0's codes and its decoder
// (sgl_kernel/quantization/fitq/fitq_codes.cuh) on the CPU; test_fitq_codes.py
// compiles and runs it, and by hand:
//   g++ -std=c++20 -Wall -Wextra -Werror -I python/sglang/kernels/jit/include
//       test/registered/unit/kernels/fitq_codes_check.cpp -o fitq_codes_check
//       && ./fitq_codes_check
// Without arguments: the multipliers and a line a code. With a type number and
// the words of a tile in hexadecimal: the tile's 256 values q. Either way it
// first checks what the kernels build on; the exit status is 1 if that fails.
#include <sgl_kernel/quantization/fitq/fitq_codes.cuh>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

using namespace sglang::fitq;

namespace {

uint32_t noise(uint32_t &state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

// The 256 values of tile `tile` of a packed step, as a kernel's thread reads
// them.
template <int kType>
void read_tile(const std::vector<uint32_t> &step, const int tile, uint8_t *q) {
  constexpr int kWords = Code<kType>::kWords;
  const auto word = [&](const int i) {
    return step[code_word_at(kWords, tile, i)];
  };
  for (int row = 0; row < 16; ++row) {
    for (int quad = 0; quad < 4; ++quad) {
      const CodePlace p = code_place<kType>(row, quad);
      const uint32_t v = code_values<kType>(p, word(p.now), word(p.before),
                                            word(p.plain), word(p.plain_b));
      for (int i = 0; i < 4; ++i) {
        q[16 * row + 4 * quad + i] = (uint8_t)(v >> (8 * i));
      }
    }
  }
}

template <int kType> bool check() {
  constexpr CodeInfo kC = Code<kType>::kInfo;
  constexpr int kWords = Code<kType>::kWords;
  bool ok = true;
  // the packed words of a step: every place taken once
  std::vector<int> taken(Code<kType>::kStepWords, 0);
  for (int tile = 0; tile < 16; ++tile) {
    for (int i = 0; i < kWords; ++i) {
      ++taken.at(code_word_at(kWords, tile, i));
    }
  }
  for (const int times : taken) {
    ok = ok && times == 1;
  }
  // a thread that holds the rows r and r + 8 has one shift, one pair of
  // multipliers and one mask for both
  for (int row = 0; row < 8; ++row) {
    for (int quad = 0; quad < 4; ++quad) {
      const CodePlace a = code_place<kType>(row, quad);
      const CodePlace b = code_place<kType>(row + 8, quad);
      ok = ok && a.shift == b.shift && a.mul == b.mul && a.mul_b == b.mul_b &&
           a.pick == b.pick && a.plain_shift == b.plain_shift &&
           a.shift_b == b.shift_b && a.plain_mask == b.plain_mask &&
           a.mask_b == b.mask_b;
      ok = ok && a.now < kC.coded_words() && a.before < kC.coded_words() &&
           b.plain < kWords && b.plain_b < kWords;
    }
  }
  // the largest sums of 32768 columns stay exact
  const int64_t top = (int64_t)127 * 32768;
  for (const int64_t q : {(int64_t)0, (int64_t)kC.twice_centre}) {
    for (const int64_t sum_a : {-top, top, top - 1}) {
      const float want =
          (float)(2 * q * sum_a - kC.twice_centre * sum_a) * 0.5f;
      ok = ok &&
           code_finish<kType>((int)(q * sum_a), (int)sum_a, 1.0f, 1.0f) == want;
    }
  }
  constexpr CodeLayout kAt(kWords, 2304, 5120);
  ok = ok && kAt.scales * 8 == (int64_t)2304 * 5120 / 8 * kWords &&
       kAt.bytes % 16 == 0 && kAt.used <= kAt.bytes;
  if (!ok) {
    std::fprintf(stderr, "%s: a check failed\n", kC.name);
  }
  return ok;
}

template <int kType> void print_line() {
  constexpr CodeInfo kC = Code<kType>::kInfo;
  std::printf("%d %s %d %d %d %d %d %d %d %d %d %d %lld\n", kC.type, kC.name,
              (int)kC.rule, kC.values, kC.window, kC.bits, kC.plain, kC.scale,
              kC.plain_scale, kC.twice_centre, kC.coded_words(),
              kC.plain_words(),
              (long long)(CodeLayout(kC.words(), 128, 5120).bytes / 128));
}

template <int kType> bool print_tile(const int count, char **words) {
  constexpr int kWords = Code<kType>::kWords;
  if (count != kWords) {
    std::fprintf(stderr, "type %d has %d words a tile, not %d\n", kType, kWords,
                 count);
    return false;
  }
  std::vector<uint32_t> step(Code<kType>::kStepWords);
  uint32_t state = 1;
  for (uint32_t &w : step) {
    w = noise(state);
  }
  uint8_t q[16][256];
  for (int tile = 0; tile < 16;
       ++tile) { // among fifteen other tiles, at every place
    const std::vector<uint32_t> saved = step;
    for (int i = 0; i < kWords; ++i) {
      step[code_word_at(kWords, tile, i)] =
          (uint32_t)std::strtoul(words[i], nullptr, 16);
    }
    read_tile<kType>(step, tile, q[tile]);
    step = saved;
    if (std::memcmp(q[tile], q[0], 256) != 0) {
      std::fprintf(stderr, "type %d: tile %d reads otherwise than tile 0\n",
                   kType, tile);
      return false;
    }
  }
  for (int i = 0; i < 256; ++i) {
    std::printf("%d%c", q[0][i], i == 255 ? '\n' : ' ');
  }
  return true;
}

// f(std::integral_constant<int, type>) for every code.
template <int kAt = 0, class F> void each_code(const F &f) {
  if constexpr (kAt < kNumCodes) {
    f(std::integral_constant<int, kCodes[kAt].type>());
    each_code<kAt + 1>(f);
  }
}

} // namespace

int main(int argc, char **argv) {
  bool ok = true;
  each_code([&](auto type) { ok = check<type.value>() && ok; });
  if (argc > 1) {
    bool known = false;
    each_code([&](auto type) {
      if (std::atoi(argv[1]) == type.value) {
        known = true;
        ok = print_tile<type.value>(argc - 2, argv + 2) && ok;
      }
    });
    return ok && known ? 0 : 1;
  }
  for (int set = 0; set < 2; ++set) {
    for (int phase = 0; phase < 4; ++phase) {
      std::printf("%08X%c", code_multiplier(set, phase),
                  phase == 3 ? '\n' : ' ');
    }
  }
  each_code([](auto type) { print_line<type.value>(); });
  return ok ? 0 : 1;
}
