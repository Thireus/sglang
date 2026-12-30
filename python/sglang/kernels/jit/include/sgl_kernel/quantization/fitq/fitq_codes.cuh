// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake: the fifteen codes of FITQ 2.0 (their windows, multipliers,
// value rules, plain bits and centres). The packed layout and this file are SGLang's.
//
// The constants of FITQ 2.0's codes, 0.5 to 6 bits a value, and what a kernel needs to read them. Also
// compiles as plain C++ (test/registered/unit/kernels/test_fitq_codes.py runs it on the CPU). The same
// table in Python: srt/model_loader/fitq_codes.py. FITQ 1.0's 2-bit code (type 1020) is not one of
// them: fitq.cuh has it.
//
// A matrix is stored rotated, as in fitq.cuh, in tiles of 16 x 16 values. A tile is `words()` words of
// 32 bits: first `coded_words()` words, ONE circular stream read from the high bit down, then the plain
// words. Step t of a tile makes `values` neighbouring values of a row, row by row:
//   x  = the `window` stream bits that end before bit (t + 1) * bits, circular over the coded words
//   a  = x * code_multiplier(0, t % 4), b = x * code_multiplier(1, t % 4), both modulo 2^32
//   c  = four values of 8 bits out of a and b, by the code's rule, for each four of the step's values
//   q  = scale * c + plain_scale * (the value's own plain bits)
//   stored value = (q - twice_centre / 2) * unit * row scale
// No byte of these sums reaches 256, so four values are made at once in one register. The unit is the
// matrix's own, from its header, never a constant of the code.
//
// The bytes of a packed matrix of n rows and k columns (n a multiple of 128, k of 256):
//   the words   tile row, 256 columns, groups of 4 words, the 16 tiles of these columns, 4 words; the
//               last group has 2 words where words() is no multiple of 4 (0.75, 1.25 and 1.75 bits)
//   4 n         the row scales, float
//   4 n         the sum of the values q of every stored row, int32
//   n / 8       the out signs, a bit a row (1: negative)
//   16          the header: magic, unit (float), input block | 128 << 16, the type's number
//   k / 8       the in signs, a bit a column
//   the rest    zero, up to 12 n bytes behind the words
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SGLANG_FITQ_INLINE __host__ __device__ __forceinline__
#else
#define SGLANG_FITQ_INLINE inline
#endif

namespace sglang {
namespace fitq {

constexpr int kCodeTypeBase = 1100;  // a code's type number: this + 4 * its bits a value
constexpr int kCodeSideBytes = 12;   // a row's share of the bytes behind the words
constexpr uint32_t kCodeMagic = 0x32515446u;

// How a and b (above) give the values 4 * part + 0 .. 3 of a step.
enum class CodeRule : int {
  kTwoBits = 0,       // 0 .. 3: the bits 2 * part and 2 * part + 1 of every byte of a
  kThreeLevels = 1,   // 0 .. 2: the same after 0, 1, 2, 3 -> 0, 1, 1, 2
  kNibble = 2,        // 0 .. 15: the low (part 0) or high (part 1) nibble of every byte of a
  kTwoNibbles = 3,    // 0 .. 30: the sum of the two nibbles of every byte of a (part 0) or b (part 1)
  kThreeNibbles = 4,  // 0 .. 45: the two of a and the low one of b
  kFourNibbles = 5,   // 0 .. 60: the two of a and the two of b
};

struct CodeInfo {
  int type;
  const char* name;  // FITQ's own
  CodeRule rule;
  int values;        // of a step: 4, 8 or 16
  int window;        // stream bits a step reads: 32 or 24
  int bits;          // new stream bits a step
  int plain;         // plain bits a value
  int scale;         // of the coded value
  int plain_scale;   // of the plain bits
  int twice_centre;  // also the largest q a value can have

  constexpr SGLANG_FITQ_INLINE int steps() const {
    return 256 / values;
  }
  constexpr SGLANG_FITQ_INLINE int coded_words() const {
    return steps() * bits / 32;
  }
  constexpr SGLANG_FITQ_INLINE int plain_words() const {
    return 8 * plain;
  }
  constexpr SGLANG_FITQ_INLINE int words() const {
    return coded_words() + plain_words();
  }
};

constexpr int kNumCodes = 15;
constexpr CodeInfo kCodes[kNumCodes] = {
    {1102, "fq0p5", CodeRule::kTwoBits, 16, 32, 8, 0, 1, 0, 3},
    {1103, "fq0p75", CodeRule::kThreeLevels, 16, 32, 12, 0, 1, 0, 2},
    {1104, "fq1", CodeRule::kNibble, 8, 32, 8, 0, 1, 0, 15},
    {1105, "fq1p25", CodeRule::kTwoNibbles, 8, 32, 10, 0, 1, 0, 30},
    {1106, "fq1p5", CodeRule::kTwoNibbles, 8, 32, 12, 0, 1, 0, 30},
    {1107, "fq1p75", CodeRule::kTwoNibbles, 4, 32, 7, 0, 1, 0, 30},
    {1108, "fq2", CodeRule::kThreeNibbles, 4, 32, 8, 0, 1, 0, 45},
    {1110, "fq2p5", CodeRule::kThreeNibbles, 4, 32, 10, 0, 1, 0, 45},
    {1112, "fq3", CodeRule::kTwoNibbles, 4, 32, 8, 1, 1, 8, 38},
    {1114, "fq3p5", CodeRule::kTwoNibbles, 4, 24, 6, 2, 1, 4, 42},
    {1116, "fq4", CodeRule::kThreeNibbles, 4, 32, 8, 2, 1, 4, 57},
    {1118, "fq4p5", CodeRule::kThreeNibbles, 4, 32, 10, 2, 1, 4, 57},
    {1120, "fq5", CodeRule::kThreeNibbles, 4, 32, 8, 3, 4, 7, 229},
    {1122, "fq5p5", CodeRule::kThreeNibbles, 4, 24, 6, 4, 3, 4, 195},
    {1124, "fq6", CodeRule::kFourNibbles, 4, 32, 8, 4, 3, 4, 240},
};

// The place of a type number in kCodes, or -1.
constexpr int code_index(const int type) {
  for (int i = 0; i < kNumCodes; ++i) {
    if (kCodes[i].type == type) {
      return i;
    }
  }
  return -1;
}

// A code as a template parameter: Code<1106>::kInfo.
template <int kType>
struct Code {
  static_assert(code_index(kType) >= 0, "no FITQ 2.0 code has this type number");
  static constexpr CodeInfo kInfo = kCodes[code_index(kType)];
  static constexpr int kWords = kInfo.words();
  static constexpr int kStepWords = 16 * kWords;  // of a tile row and 256 columns
};

// Multiplier `phase` (step % 4) of the first (set 0) or second set.
constexpr SGLANG_FITQ_INLINE uint32_t code_multiplier(const int set, const int phase) {
  return set == 0 ? (phase == 0   ? 0xA4B0A0D3u
                     : phase == 1 ? 0x56A38BFBu
                     : phase == 2 ? 0x67BC822Du
                                  : 0xED744423u)
                  : (phase == 0   ? 0xCA260199u
                     : phase == 1 ? 0xE0A3BAE7u
                     : phase == 2 ? 0x30541CA5u
                                  : 0x6764AA37u);
}

// Where four neighbouring values of a tile come from: all a thread has to know before its loop. The
// rows r and r + 8 of a tile differ in the word numbers only.
struct CodePlace {
  int now, before;      // the coded words of the window: the one it ends in and the one before
  int shift;            // the window = (before : now) >> shift
  uint32_t mul, mul_b;  // mul_b: for the rules of three and four nibbles
  int pick;             // the shift that takes the part's bits, for the rules of a byte's part
  int plain, plain_b;   // the plain words, numbered in the whole tile
  int plain_shift, shift_b;
  uint32_t plain_mask, mask_b;  // mask_b is 0 unless the code has 3 plain bits
};

// The place of the values 4 * quad .. 4 * quad + 3 of row `row` of a tile (both constants of the
// compiler or not).
template <int kType>
constexpr SGLANG_FITQ_INLINE CodePlace code_place(const int row, const int quad) {
  constexpr CodeInfo kC = Code<kType>::kInfo;
  constexpr int kQuads = kC.values / 4;  // of a step
  const int step = (4 * row + quad) / kQuads;
  const int part = quad % kQuads;
  const int phase = step % 4;
  const int end = (step + 1) * kC.bits;
  CodePlace p{};
  p.now = (end - 1) / 32;
  p.before = (p.now + kC.coded_words() - 1) % kC.coded_words();  // circular over the coded words only
  p.shift = (32 - end % 32) % 32;
  p.mul = code_multiplier(kC.rule == CodeRule::kTwoNibbles ? part : 0, phase);
  p.mul_b = code_multiplier(1, phase);
  p.pick = (kC.rule == CodeRule::kNibble ? 4 : 2) * part;
  p.plain = p.plain_b = kC.plain > 0 ? kC.coded_words() : 0;
  if (kC.plain == 1) {
    p.plain += step / 8;
    p.plain_shift = step % 8;
    p.plain_mask = 0x01010101u;
  } else if (kC.plain == 2) {
    p.plain += step / 4;
    p.plain_shift = 2 * (step % 4);
    p.plain_mask = 0x03030303u;
  } else if (kC.plain == 4) {
    p.plain += step / 2;
    p.plain_shift = 4 * (step % 2);
    p.plain_mask = 0x0F0F0F0Fu;
  } else if (kC.plain == 3) {  // eight steps in three words: the last two of them in pieces
    const int first = p.plain + 3 * (step / 8);
    const int s = step % 8;
    p.plain = first + (s < 6 ? s / 2 : s - 6);
    p.plain_shift = s < 6 ? 3 * (s % 2) : s;
    p.plain_mask = s < 6 ? 0x07070707u : s == 6 ? 0x03030303u : 0x01010101u;
    p.plain_b = first + (s < 6 ? 0 : s - 5);
    p.shift_b = s == 6 ? 4 : s == 7 ? 5 : 0;
    p.mask_b = s == 6 ? 0x04040404u : s == 7 ? 0x06060606u : 0u;
  }
  return p;
}

// Per byte: the sum of its two nibbles.
constexpr SGLANG_FITQ_INLINE uint32_t code_nibble_sums(const uint32_t a) {
  return a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
}

// The four values q of a place, a byte each, the first column in the low byte. now, before, plain and
// plain_b: the tile's words of these numbers (the last two are not looked at without plain bits, plain_b
// only with 3 of them).
template <int kType>
SGLANG_FITQ_INLINE uint32_t code_values(
    const CodePlace& p, const uint32_t now, const uint32_t before, const uint32_t plain, const uint32_t plain_b) {
  constexpr CodeInfo kC = Code<kType>::kInfo;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  uint32_t x = __funnelshift_r(now, before, p.shift);
#else
  uint32_t x = (uint32_t)((((uint64_t)before << 32) | now) >> p.shift);
#endif
  if constexpr (kC.window == 24) {
    x &= 0xFFFFFFu;  // before the product: the bits above would reach its high bytes
  }
  const uint32_t a = x * p.mul;
  uint32_t c = 0;
  if constexpr (kC.rule == CodeRule::kTwoBits) {
    c = (a >> p.pick) & 0x03030303u;
  } else if constexpr (kC.rule == CodeRule::kThreeLevels) {
    c = ((a - ((a >> 1) & 0x55555555u)) >> p.pick) & 0x03030303u;
  } else if constexpr (kC.rule == CodeRule::kNibble) {
    c = (a >> p.pick) & 0x0F0F0F0Fu;
  } else if constexpr (kC.rule == CodeRule::kTwoNibbles) {
    c = code_nibble_sums(a);
  } else if constexpr (kC.rule == CodeRule::kThreeNibbles) {
    c = code_nibble_sums(a) + ((x * p.mul_b) & 0x0F0F0F0Fu);
  } else {
    c = code_nibble_sums(a) + code_nibble_sums(x * p.mul_b);
  }
  if constexpr (kC.plain > 0) {
    uint32_t f = (plain >> p.plain_shift) & p.plain_mask;
    if constexpr (kC.plain == 3) {
      f |= (plain_b >> p.shift_b) & p.mask_b;
    }
    c = (uint32_t)kC.scale * c + (uint32_t)kC.plain_scale * f;
  }
  return c;
}

// Word `word` of tile `tile` (0 .. 15) in the packed words of a tile row and 256 columns, for a code of
// `words` words a tile: the word's place in tile 0, and what a tile adds to it.
constexpr SGLANG_FITQ_INLINE int code_word_first(const int word) {
  return 64 * (word / 4) + word % 4;
}
constexpr SGLANG_FITQ_INLINE int code_word_stride(const int words, const int word) {
  return word < words / 4 * 4 ? 4 : 2;
}
constexpr SGLANG_FITQ_INLINE int code_word_at(const int words, const int tile, const int word) {
  return code_word_first(word) + tile * code_word_stride(words, word);
}

// Where the parts of a matrix of n rows and k columns start (bytes).
struct CodeLayout {
  int64_t scales, sums, out_signs, header, in_signs, used, bytes;
  constexpr SGLANG_FITQ_INLINE CodeLayout(const int words, const int n, const int k)
      : scales((int64_t)n * (k / 256) * 4 * words),
        sums(scales + 4 * (int64_t)n),
        out_signs(sums + 4 * (int64_t)n),
        header(out_signs + n / 8),
        in_signs(header + 16),
        used(in_signs + k / 8),
        bytes(scales + kCodeSideBytes * (int64_t)n) {}
};

// A rotated output value from its integer sum: acc = sum a q over the whole row with SIGNED activations
// a (of a sum over a + 128 take 128 * the row's sum of q first), sum_a = sum a, row_scale = the row's
// scale times the unit. The centre is half a whole number: twice the value is an exact int32 up to 32768
// columns, so it rounds once, on its way to a float.
template <int kType>
SGLANG_FITQ_INLINE float code_finish(const int acc, const int sum_a, const float act_scale, const float row_scale) {
  constexpr uint32_t kTwiceCentre = Code<kType>::kInfo.twice_centre;
  const float twice = (float)(int)(2u * (uint32_t)acc - kTwiceCentre * (uint32_t)sum_a);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __fmul_rn(__fmul_rn(__fmul_rn(twice, 0.5f), act_scale), row_scale);
#else
  return ((twice * 0.5f) * act_scale) * row_scale;
#endif
}

// What the entries of the table have to agree on.
constexpr bool codes_agree() {
  constexpr int kLargest[6] = {3, 2, 15, 30, 45, 60};  // of a rule
  for (int i = 0; i < kNumCodes; ++i) {
    const CodeInfo& c = kCodes[i];
    const int largest = c.scale * kLargest[(int)c.rule] + c.plain_scale * ((1 << c.plain) - 1);
    if (code_index(c.type) != i || c.words() != 2 * (c.type - kCodeTypeBase) || c.steps() * c.bits % 32 != 0 ||
        c.twice_centre != largest || largest > 255) {
      return false;
    }
  }
  return true;
}
static_assert(codes_agree(), "the table of FITQ 2.0's codes contradicts itself");

}  // namespace fitq
}  // namespace sglang
