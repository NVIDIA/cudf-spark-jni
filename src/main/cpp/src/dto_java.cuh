/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

// Java `Double.toString` parity for the raw-map float renderer.
//
// Two exact algorithms:
//
// 1. `dtoa_java` -- the legacy `FloatingDecimal.dtoa` binary-to-decimal digit
// generator
//    (`isCompatibleFormat == true`, the `Double.toString` layout) ported from
//    OpenJDK 11 (the legacy JVM family Spark 3.5.x supports; JDK 8/11/17 share
//    the algorithm), over a uint64-limb port of `FDBigInteger`. JDK 19+ swapped
//    this algorithm for Schubfach, which renders a small class of bits
//    differently (e.g. the `1e23`-nearest pattern and some `1e-323` neighbors);
//    gtest oracle vectors stay inside the set where JDK 11 and JDK 25 agree,
//    and the CPU oracle sweep pins the port itself against JDK 11 output over
//    millions of random bit patterns.
// 2. `parse_decimal_java` -- the `readJavaFormatString` scanner restricted to
// the JSON number
//    grammar plus an exact decimal -> binary conversion. Because Java's own
//    bignum correction loop exists to achieve a correctly rounded result, the
//    direct single-rounding conversion (exact bignum mantissa, one
//    round-to-nearest-even) matches Java's bits bit-for-bit. This replaces the
//    `stod` + rounded-`exp10` path that loses bits for values like `1e-24` and
//    renders `1.7976931348623158e308` as infinity.
//
// JSON output contract (the only consumer): finite numbers render exactly as
// `Double.toString` in the JDK 11 legacy layout -- except short in-range floats, which the
// `ftos_fast_path` gate routes to `ftos_converter`'s shortest-repr render instead (the
// residual short-in-range render divergence is accepted and oracle-enumerated). The
// specials render QUOTED (`"NaN"`, `"Infinity"`, `"-Infinity"`) the way the raw-map engine
// emits them; signed zero is an unquoted number.
//
// Java `long` arithmetic is emulated with uint64 two's-complement words and
// `__int128` intermediates, bit-identical to JLS long semantics. The 56-limb
// bignum capacity bounds the worst reachable operand: 1000 significant digits
// (~52 limbs) plus 5^1325 (~49 limbs) in the tiny-value correction path, with
// the two peaks never coinciding (a 1000-digit mantissa forces the 5^k factor
// to 1); the dtoa side needs at most ~16 limbs. Lexemes whose decimal
// exponent leaves the double range are pre-gated to +/-Infinity/+/-0.0 in
// `parse_decimal_java` before any bignum work, and the multiply path rejects
// products whose bit length exceeds the buffer (bitlen(mantissa) + bitlen(5^e10)
// > 3584) the same way, so a near-cap mantissa times a large exponent cannot
// overflow either.
// Bignum work lives in noinline functions so their stack frames stay off the
// verbatim fast paths. Floating-point steps Java performs as separate
// operations use explicit round-to-nearest intrinsics on device so nvcc
// cannot contract them into FMAs and shift an estimate by an ulp.

#if defined(__CUDACC__)
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#else
#include <cassert>
#include <cstdint>
#endif

#include <cstring>

#if defined(__CUDACC__) || defined(__CUDA_ARCH__)
#define JAVA_DTO_DEVICE       __device__ inline
#define JAVA_DTO_NOINLINE     __device__ __noinline__
#define JAVA_DTO_TABLE        __device__ __constant__
#define JAVA_DTO_MUL_RN(a, b) __dmul_rn(a, b)
#define JAVA_DTO_ADD_RN(a, b) __dadd_rn(a, b)
#define JAVA_DTO_SUB_RN(a, b) __dsub_rn(a, b)
#define JAVA_DTO_DIV_RN(a, b) __ddiv_rn(a, b)
#else
#define JAVA_DTO_DEVICE       inline
#define JAVA_DTO_NOINLINE     inline
#define JAVA_DTO_TABLE        constexpr
// The host oracle compiles this header with -ffp-contract=off; plain operators
// then match Java.
#define JAVA_DTO_MUL_RN(a, b) ((a) * (b))
#define JAVA_DTO_ADD_RN(a, b) ((a) + (b))
#define JAVA_DTO_SUB_RN(a, b) ((a) - (b))
#define JAVA_DTO_DIV_RN(a, b) ((a) / (b))
#endif

#if !defined(__SIZEOF_INT128__)
#error "128-bit integer support required"
#endif

namespace spark_rapids_jni {
namespace dto_java {

constexpr int EXP_SHIFT            = 52;
constexpr int64_t FRACT_HOB        = 1ll << EXP_SHIFT;  // implicit high-order bit of the mantissa
constexpr int64_t EXP_ONE          = 1023ll << EXP_SHIFT;
constexpr int64_t SIGNIF_BIT_MASK  = FRACT_HOB - 1;
constexpr int EXP_BIAS             = 1023;
constexpr int MAX_DECIMAL_EXPONENT = 308;
constexpr int MIN_DECIMAL_EXPONENT = -324;

JAVA_DTO_DEVICE uint64_t umul128(uint64_t const a, uint64_t const b, uint64_t* const hi)
{
  __uint128_t const p = static_cast<__uint128_t>(a) * b;
  *hi                 = static_cast<uint64_t>(p >> 64);
  return static_cast<uint64_t>(p);
}

// Count trailing zero bits. `__builtin_ctzll` is host-only under nvcc; the
// device path uses CUDA's `__ffsll` (1-based LSB position) instead. Callers
// guarantee a nonzero operand.
JAVA_DTO_DEVICE int dto_ctz64(uint64_t v)
{
#if defined(__CUDA_ARCH__)
  return __ffsll(static_cast<long long>(v)) - 1;
#else
  return __builtin_ctzll(v);
#endif
}

//===== uint64-limb big integer (FDBigInteger semantics, fixed capacity) =====

constexpr int BI_CAP = 56;  // limbs; see the header comment for the bound derivation

struct bigval {
  uint64_t w[BI_CAP];  // little-endian limbs
  int n_words;         // significant limbs
  int offset;          // value = words * 2^(64 * offset)
};

JAVA_DTO_DEVICE void bi_trim(bigval& v)
{
  while (v.n_words > 0 && v.w[v.n_words - 1] == 0ull) {
    --v.n_words;
  }
  if (v.n_words == 0) { v.offset = 0; }
}

JAVA_DTO_DEVICE int bi_size(bigval const& v) { return v.n_words + v.offset; }

JAVA_DTO_DEVICE int bi_bitlen(bigval const& v)
{
  if (v.n_words == 0) { return 0; }
  return 64 * (v.offset + v.n_words - 1) +
         (64 - static_cast<int>(__builtin_clzll(v.w[v.n_words - 1])));
}

JAVA_DTO_TABLE uint64_t const POW5_CHUNK[23] = {1ull,
                                                5ull,
                                                25ull,
                                                125ull,
                                                625ull,
                                                3125ull,
                                                15625ull,
                                                78125ull,
                                                390625ull,
                                                1953125ull,
                                                9765625ull,
                                                48828125ull,
                                                244140625ull,
                                                1220703125ull,
                                                6103515625ull,
                                                30517578125ull,
                                                152587890625ull,
                                                762939453125ull,
                                                3814697265625ull,
                                                19073486328125ull,
                                                95367431640625ull,
                                                476837158203125ull,
                                                2384185791015625ull};

// value = value * scale + addend, in place (exact while the result fits BI_CAP
// limbs).
JAVA_DTO_NOINLINE void bi_mul_add_me(bigval& v, uint64_t const scale, uint64_t const addend)
{
  uint64_t carry = addend;
  for (int k = 0; k < v.n_words; ++k) {
    uint64_t hi;
    uint64_t const lo   = umul128(v.w[k], scale, &hi);
    __uint128_t const s = static_cast<__uint128_t>(lo) + carry;
    v.w[k]              = static_cast<uint64_t>(s);
    carry               = hi + static_cast<uint64_t>(s >> 64);
  }
  if (carry != 0ull) {
    assert(v.n_words < BI_CAP && "bigval capacity");
    v.w[v.n_words++] = carry;
  }
  bi_trim(v);
}

// value = 5^p5 * 2^p2, p5 <= 1325, p2 >= 0.
JAVA_DTO_NOINLINE bigval bi_pow52(uint32_t p5, uint32_t p2)
{
  bigval r{};
  r.w[0]    = 1ull;
  r.n_words = 1;
  while (p5 > 0) {
    uint32_t const k = p5 > 22u ? 22u : p5;
    p5 -= k;
    uint64_t const chunk = POW5_CHUNK[k];
    uint64_t carry       = 0;
    for (int i = 0; i < r.n_words; ++i) {
      uint64_t hi;
      uint64_t const lo   = umul128(r.w[i], chunk, &hi);
      __uint128_t const s = static_cast<__uint128_t>(lo) + carry;
      r.w[i]              = static_cast<uint64_t>(s);
      carry               = hi + static_cast<uint64_t>(s >> 64);
    }
    if (carry != 0ull) {
      assert(r.n_words < BI_CAP && "bigval capacity");
      r.w[r.n_words++] = carry;
    }
  }
  r.offset += static_cast<int>(p2 >> 6);
  uint32_t const bc = p2 & 63u;
  if (bc != 0) {
    uint64_t carry = 0;
    for (int i = 0; i < r.n_words; ++i) {
      uint64_t const nc = r.w[i] >> (64u - bc);
      r.w[i]            = (r.w[i] << bc) | carry;
      carry             = nc;
    }
    if (carry != 0ull) {
      assert(r.n_words < BI_CAP && "bigval capacity");
      r.w[r.n_words++] = carry;
    }
    bi_trim(r);
  }
  return r;
}

// value = m * 5^p5 * 2^p2 for a 64-bit m.
JAVA_DTO_NOINLINE bigval bi_mul_pow52(uint64_t const m, uint32_t p5, uint32_t p2)
{
  bigval r = bi_pow52(p5, 0);
  if (m != 1ull) { bi_mul_add_me(r, m, 0); }
  if (p2 != 0) {
    r.offset += static_cast<int>(p2 >> 6);
    uint32_t const bc = p2 & 63u;
    if (bc != 0) {
      uint64_t sh_carry = 0;
      for (int k = 0; k < r.n_words; ++k) {
        uint64_t const nc = r.w[k] >> (64u - bc);
        r.w[k]            = (r.w[k] << bc) | sh_carry;
        sh_carry          = nc;
      }
      if (sh_carry != 0ull) {
        assert(r.n_words < BI_CAP && "bigval capacity");
        r.w[r.n_words++] = sh_carry;
      }
      bi_trim(r);
    }
  }
  return r;
}

JAVA_DTO_DEVICE bigval bi_left_shift(bigval const& v, int shift)
{
  bigval r = v;
  if (shift == 0 || r.n_words == 0) { return r; }
  r.offset += shift >> 6;
  uint32_t const bc = static_cast<uint32_t>(shift) & 63u;
  if (bc != 0) {
    uint64_t carry = 0;
    for (int k = 0; k < r.n_words; ++k) {
      uint64_t const nc = r.w[k] >> (64u - bc);
      r.w[k]            = (r.w[k] << bc) | carry;
      carry             = nc;
    }
    if (carry != 0ull) {
      assert(r.n_words < BI_CAP && "bigval capacity");
      r.w[r.n_words++] = carry;
    }
    bi_trim(r);
  }
  return r;
}

// Bit `i` (0 = least significant) of the bignum value.
JAVA_DTO_DEVICE uint64_t bi_bit(bigval const& v, int i)
{
  int const pos = i >> 6;  // absolute limb: stored limbs occupy absolute [offset, offset+n_words)
  int const off = i & 63;
  if (pos < v.offset || pos >= v.offset + v.n_words) { return 0ull; }
  return (v.w[pos - v.offset] >> off) & 1ull;
}

// Reads limb `i` of the window aligned at absolute limb `lo` (0 outside the
// significant span): absolute position p = lo + i maps to v's limb p -
// v.offset.
JAVA_DTO_DEVICE uint64_t bi_limb(bigval const& v, int lo, int i)
{
  int const idx = i + lo - v.offset;
  return (idx >= 0 && idx < v.n_words) ? v.w[idx] : 0ull;
}

JAVA_DTO_DEVICE int bi_cmp(bigval const& a, bigval const& b)
{
  int const as = bi_size(a);
  int const bs = bi_size(b);
  if (as > bs) { return 1; }
  if (as < bs) { return -1; }
  int const lo  = a.offset < b.offset ? a.offset : b.offset;
  int const ahi = a.offset + a.n_words;
  int const bhi = b.offset + b.n_words;
  int const lim = (ahi > bhi ? ahi : bhi) - lo;
  for (int i = lim - 1; i >= 0; --i) {
    uint64_t const av = bi_limb(a, lo, i);
    uint64_t const bv = bi_limb(b, lo, i);
    if (av != bv) { return av > bv ? 1 : -1; }
  }
  return 0;
}

// cmp(this, x + y). The union span of dtoa operands never exceeds 2 * BI_CAP
// limbs; the sum gains at most one carry limb, which the workspace covers.
JAVA_DTO_DEVICE int bi_add_cmp(bigval const& t, bigval const& x, bigval const& y)
{
  int const lo  = x.offset < y.offset ? x.offset : y.offset;
  int const xhi = x.offset + x.n_words;
  int const yhi = y.offset + y.n_words;
  int const hi  = xhi > yhi ? xhi : yhi;
  uint64_t sum[2 * BI_CAP + 1];
  int const lim = hi - lo;
  assert(lim <= 2 * BI_CAP && "add span");
  uint64_t carry = 0;
  for (int i = 0; i < lim; ++i) {
    __uint128_t const s = static_cast<__uint128_t>(bi_limb(x, lo, i)) + bi_limb(y, lo, i) + carry;
    sum[i]              = static_cast<uint64_t>(s);
    carry               = static_cast<uint64_t>(s >> 64);
  }
  int sum_lim = carry != 0ull ? lim + 1 : lim;
  if (carry != 0ull) { sum[lim] = carry; }
  // Compare t against sum * 2^(64*lo): trim the sum's top zeros first (carry
  // limb may be the only content there).
  while (sum_lim > 0 && sum[sum_lim - 1] == 0ull) {
    --sum_lim;
  }
  int const t_hi = bi_size(t);
  int const s_hi = sum_lim + lo;
  if (t_hi > s_hi) { return 1; }
  if (t_hi < s_hi) { return -1; }
  for (int i = sum_lim - 1; i >= 0; --i) {
    uint64_t const tv = bi_limb(t, lo, i);
    if (tv != sum[i]) { return tv > sum[i] ? 1 : -1; }
  }
  return 0;
}

// this = this - q * S (S's span may extend below this's); returns the borrow
// (<= 0).
JAVA_DTO_DEVICE int64_t bi_mult_diff_me(bigval& t, int64_t const q, bigval const& s)
{
  if (q == 0) { return 0; }
  int64_t diff    = 0;
  int const delta = s.offset - t.offset;  // may be negative
  if (delta >= 0) {
    for (int i = 0; i < s.n_words; ++i) {
      int const ti = delta + i;
      assert(ti < BI_CAP && "bigval capacity");
      __int128_t const d = static_cast<__int128_t>(t.w[ti]) -
                           static_cast<__int128_t>(q) * static_cast<__int128_t>(s.w[i]) + diff;
      t.w[ti] = static_cast<uint64_t>(d);
      diff    = static_cast<int64_t>(d >> 64);
    }
    return diff;
  }
  // q*S extends below t: rebuild into a fresh aligned buffer. A negative result
  // needs the exact two's-complement view (the caller's add-back walks every
  // limb), so sign-extend the borrow across the whole buffer and report the
  // width as full.
  int const shift = -delta;
  bigval r{};
  int const lim = shift + s.n_words;
  assert(lim <= BI_CAP && "bigval capacity");
  for (int i = 0; i < lim; ++i) {
    __int128_t const d = (i < shift ? 0 : static_cast<__int128_t>(t.w[i - shift])) -
                         static_cast<__int128_t>(q) * static_cast<__int128_t>(s.w[i]) + diff;
    r.w[i] = static_cast<uint64_t>(d);
    diff   = static_cast<int64_t>(d >> 64);
  }
  r.n_words = BI_CAP;
  r.offset  = s.offset;
  if (diff < 0) {
    for (int i = lim; i < BI_CAP; ++i) {
      r.w[i] = ~0ull;
    }
  } else {
    for (int i = lim; i < BI_CAP; ++i) {
      r.w[i] = 0ull;
    }
  }
  t = r;
  return diff;
}

// this = 10 * this (in place); returns the carry out (0 under the normalization
// contract).
JAVA_DTO_DEVICE uint64_t bi_mult_by_10(bigval& v)
{
  uint64_t carry = 0;
  for (int k = 0; k < v.n_words; ++k) {
    __uint128_t const p = static_cast<__uint128_t>(v.w[k]) * 10ull + carry;
    v.w[k]              = static_cast<uint64_t>(p);
    carry               = static_cast<uint64_t>(p >> 64);
  }
  if (carry != 0ull) {
    assert(v.n_words < BI_CAP && "bigval capacity");
    v.w[v.n_words++] = carry;
  }
  bi_trim(v);
  return carry;
}

// Exact signed subtract: returns |a - b| with *neg = (a < b). Both trimmed.
JAVA_DTO_DEVICE bigval bi_sub_signed(bigval const& a, bigval const& b, bool* const neg)
{
  int const c = bi_cmp(a, b);
  if (c == 0) {
    *neg = false;
    bigval r{};
    return r;
  }
  *neg                = c < 0;
  bigval const& big   = c > 0 ? a : b;
  bigval const& small = c > 0 ? b : a;
  int const lo        = big.offset < small.offset ? big.offset : small.offset;
  int const bhi       = big.offset + big.n_words;
  int const shi       = small.offset + small.n_words;
  int const hi        = bhi > shi ? bhi : shi;
  bigval r{};
  int64_t borrow = 0;
  for (int i = 0; i < hi - lo; ++i) {
    __int128_t const d = static_cast<__int128_t>(bi_limb(big, lo, i)) -
                         static_cast<__int128_t>(bi_limb(small, lo, i)) + borrow;
    r.w[i] = static_cast<uint64_t>(d);
    borrow = static_cast<int64_t>(d >> 64);
  }
  assert(borrow == 0 && "magnitude subtraction borrow");
  r.n_words = hi - lo;
  r.offset  = lo;
  bi_trim(r);
  return r;
}

// q = this / S; this = 10 * (this mod S). Preconditions match
// `FDBigInteger.quoRemIteration`: equal sizes, both trimmed, this < 10 * S. The
// digit comes from an exact signed remainder, so the estimate is merely a hint
// and no wrap/add-back subtleties exist.
JAVA_DTO_DEVICE int bi_quo_rem10_by(bigval& t, bigval const& s)
{
  int const t_size = bi_size(t);
  int const s_size = bi_size(s);
  if (t_size < s_size) {
    bi_mult_by_10(t);
    return 0;
  }
  assert(t_size == s_size && "quoRemIteration requires equal sizes");
  int const lo             = t.offset < s.offset ? t.offset : s.offset;
  __uint128_t const t_head = (static_cast<__uint128_t>(bi_limb(t, lo, bi_size(t) - lo - 1)) << 64) |
                             bi_limb(t, lo, bi_size(t) - lo - 2);
  uint64_t const s_top = bi_limb(s, lo, bi_size(s) - lo - 1);
  int64_t q = s_top != 0ull ? static_cast<int64_t>(static_cast<uint64_t>(t_head >> 64) / s_top) : 0;
  if (q > 9) { q = 9; }
  if (q < 0) { q = 0; }
  bool neg = false;
  bigval rem{};
  if (q == 0) {
    rem = t;  // nothing to subtract
  } else {
    bigval qs = s;
    if (q > 1) { bi_mul_add_me(qs, static_cast<uint64_t>(q), 0); }
    rem = bi_sub_signed(t, qs, &neg);
  }
  while (neg) {  // rem = |rem|, true value rem - qs < 0: add S back one at a time
    bigval const mag = rem;
    rem = bi_sub_signed(s, mag, &neg);  // neg = (S < |rem|): stays negative only if |rem| > S
    --q;
    assert(q >= 0 && "digit underflow");
  }
  while (bi_cmp(rem, s) >= 0) {
    bigval const mag   = rem;
    bool const tmp_neg = false;
    rem                = bi_sub_signed(mag, s, &neg);
    (void)tmp_neg;
    assert(!neg && "remainder subtraction must stay positive");
    ++q;
    assert(q <= 10 && "digit overflow");
  }
  t = rem;
  bi_mult_by_10(t);
  return static_cast<int>(q);
}

// Sum of two non-negative trimmed values.
JAVA_DTO_DEVICE bigval bi_add(bigval const& a, bigval const& b)
{
  int const lo  = a.offset < b.offset ? a.offset : b.offset;
  int const ahi = a.offset + a.n_words;
  int const bhi = b.offset + b.n_words;
  int const hi  = ahi > bhi ? ahi : bhi;
  bigval r{};
  uint64_t carry = 0;
  for (int i = 0; i < hi - lo; ++i) {
    __uint128_t const s = static_cast<__uint128_t>(bi_limb(a, lo, i)) +
                          static_cast<__uint128_t>(bi_limb(b, lo, i)) + carry;
    r.w[i] = static_cast<uint64_t>(s);
    carry  = static_cast<uint64_t>(s >> 64);
  }
  r.n_words = hi - lo;
  r.offset  = lo;
  if (carry != 0ull) {
    assert(hi - lo < BI_CAP && "bigval capacity");
    r.w[hi - lo] = carry;
    ++r.n_words;
  }
  bi_trim(r);
  return r;
}

// minuend - subtrahend, both trimmed, minuend >= subtrahend.
JAVA_DTO_DEVICE bigval bi_sub(bigval const& m, bigval const& s)
{
  int const lo  = m.offset < s.offset ? m.offset : s.offset;
  int const mhi = m.offset + m.n_words;
  int const shi = s.offset + s.n_words;
  int const hi  = mhi > shi ? mhi : shi;
  bigval r{};
  int64_t borrow = 0;
  for (int i = 0; i < hi - lo; ++i) {
    __int128_t const d = static_cast<__int128_t>(bi_limb(m, lo, i)) -
                         static_cast<__int128_t>(bi_limb(s, lo, i)) + borrow;
    r.w[i] = static_cast<uint64_t>(d);
    borrow = static_cast<int64_t>(d >> 64);
  }
  assert(borrow == 0 && "minuend must be >= subtrahend");
  r.n_words = hi - lo;
  r.offset  = lo;
  bi_trim(r);
  return r;
}

// floor(a / b) with *rem set to a - q*b (both non-negative, trimmed). MSB-first
// restoring division: q accumulates by shifting, r holds the remainder.
JAVA_DTO_DEVICE bigval bi_div_qr(bigval const& a, bigval const& b, bigval* const rem)
{
  uint64_t q = 0;
  bigval r{};
  int const n_bits = bi_bitlen(a);
  for (int i = n_bits - 1; i >= 0; --i) {
    r                  = bi_left_shift(r, 1);
    uint64_t const bit = bi_bit(a, i);
    if (bit != 0ull) {
      r.w[0] |= bit;
      if (r.n_words == 0) { r.n_words = 1; }
    }
    bi_trim(r);
    if (bi_cmp(r, b) >= 0) {
      r = bi_sub(r, b);
      q = (q << 1) | 1ull;
    } else {
      q = q << 1;
    }
  }
  *rem = r;
  bigval out{};
  out.w[0]    = q;
  out.n_words = q != 0ull ? 1 : 0;
  return out;
}

//===== legacy dtoa (FloatingDecimal.dtoa, isCompatibleFormat == true) =====

struct dtoa_digits {
  char digits[20];  // significant digits, MSD first
  int first_digit_index;
  int n_digits;
  int dec_exponent;  // value = 0.<digits> * 10^dec_exponent
};

JAVA_DTO_DEVICE void dtoa_round_up(dtoa_digits& d)
{
  int i  = d.first_digit_index + d.n_digits - 1;
  char q = d.digits[i];
  if (q == '9') {
    while (q == '9' && i > d.first_digit_index) {
      d.digits[i] = '0';
      q           = d.digits[--i];
    }
    if (q == '9') {  // carry out of the leading digit: 99..9 -> 1 with an
                     // exponent bump
      d.dec_exponent += 1;
      d.digits[d.first_digit_index] = '1';
      return;
    }
  }
  d.digits[i] = static_cast<char>(q + 1);
}

JAVA_DTO_TABLE uint64_t const DEV_POW5_LONG[23] = {1ull,
                                                   5ull,
                                                   25ull,
                                                   125ull,
                                                   625ull,
                                                   3125ull,
                                                   15625ull,
                                                   78125ull,
                                                   390625ull,
                                                   1953125ull,
                                                   9765625ull,
                                                   48828125ull,
                                                   244140625ull,
                                                   1220703125ull,
                                                   6103515625ull,
                                                   30517578125ull,
                                                   152587890625ull,
                                                   762939453125ull,
                                                   3814697265625ull,
                                                   19073486328125ull,
                                                   95367431640625ull,
                                                   476837158203125ull,
                                                   2384185791015625ull};

JAVA_DTO_DEVICE void dtoa_develop_long_digits(dtoa_digits& out,
                                              int dec_exponent,
                                              uint64_t lvalue,
                                              int insignificant_digits)
{
  if (insignificant_digits != 0) {
    // 10^i == 5^i * 2^i; round based on the discarded low-order bits.
    uint64_t const pow10   = DEV_POW5_LONG[insignificant_digits] << insignificant_digits;
    uint64_t const residue = lvalue % pow10;
    lvalue /= pow10;
    dec_exponent += insignificant_digits;
    if (residue >= (pow10 >> 1)) { ++lvalue; }
  }
  // Java writes digits right to left, bumping dec_exponent once per stored
  // digit except the final one, after a prefix loop that discards trailing
  // zeros (one bump each).
  char buf[20];
  int n      = 0;
  uint64_t v = lvalue;
  while (v > 0ull) {
    buf[n++] = static_cast<char>('0' + v % 10ull);
    v /= 10ull;
  }
  // Prefix loop: buf[0..) hold the least-significant digits; drop trailing
  // zeros (bump each).
  int trailing = 0;
  while (trailing < n - 1 && buf[trailing] == '0') {
    ++trailing;
  }
  dec_exponent += trailing;
  // Main loop: kept digits each bump except the final one.
  int const kept = n - trailing;
  dec_exponent += kept - 1;
  out.first_digit_index = 0;
  out.n_digits          = kept;
  out.dec_exponent      = dec_exponent + 1;
  for (int i = 0; i < kept; ++i) {
    out.digits[i] = buf[n - 1 - i];
  }
}

JAVA_DTO_DEVICE int dtoa_estimate_dec_exp(int64_t fract_bits, int bin_exp)
{
  // `longBitsToDouble`, not an integer conversion: the bit pattern must be
  // reinterpreted.
  uint64_t const d2_bits =
    static_cast<uint64_t>(EXP_ONE | (fract_bits & static_cast<int64_t>(SIGNIF_BIT_MASK)));
  double d2;
  std::memcpy(&d2, &d2_bits, sizeof(double));
  double const step1 = JAVA_DTO_SUB_RN(d2, 1.5);
  double const step2 = JAVA_DTO_MUL_RN(step1, 0.289529654);
  double const step3 = JAVA_DTO_ADD_RN(step2, 0.176091259);
  double const step4 = JAVA_DTO_MUL_RN(static_cast<double>(bin_exp), 0.301029995663981);
  double const d     = JAVA_DTO_ADD_RN(step3, step4);
  uint64_t d_bits;
  std::memcpy(&d_bits, &d, sizeof(double));
  int const exponent = static_cast<int>((d_bits >> EXP_SHIFT) & 0x7ffull) - EXP_BIAS;
  bool const is_neg  = (d_bits >> 63) != 0;
  if (exponent >= 0 && exponent < 52) {
    uint64_t const mask = static_cast<uint64_t>(SIGNIF_BIT_MASK) >> exponent;
    int const r         = static_cast<int>(
      ((d_bits & static_cast<uint64_t>(SIGNIF_BIT_MASK)) | static_cast<uint64_t>(FRACT_HOB)) >>
      (EXP_SHIFT - exponent));
    return is_neg ? ((mask & d_bits) == 0ull ? -r : -r - 1) : r;
  }
  if (exponent < 0) {
    return (d_bits & ~static_cast<uint64_t>(1ull << 63)) == 0ull ? 0 : (is_neg ? -1 : 0);
  }
  return static_cast<int>(d);
}

// insignificantDigits(1 << p2), tabulated in FloatingDecimal.
// File-scope `__constant__` table: `JAVA_DTO_TABLE` is not legal on a
// function-local automatic array, and a plain local array would be
// dynamically indexed out of local memory.
JAVA_DTO_TABLE int const DEV_INSIG_POW2[64] = {
  0,  0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  9,  10, 10, 10, 11, 11, 11, 12, 12, 12, 12,
  13, 13, 13, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19};

JAVA_DTO_DEVICE int dtoa_insignificant_digits_for_pow2(int p2)
{
  return (p2 > 1 && p2 < 64) ? DEV_INSIG_POW2[p2] : 0;
}

// 5^n as a 128-bit value (n <= 34 keeps the long-path gate's operands
// representable).
JAVA_DTO_DEVICE unsigned __int128 pow5_u128(uint32_t n)
{
  unsigned __int128 r = 1;
  for (uint32_t i = 0; i < n; ++i) {
    r *= 5;
  }
  return r;
}

// Low 64 bits of v >> n, asserting the shift is exact (everything above the
// window is zero). Used to derive the JDK small-path's 64-bit operands from
// their bignum twins.
JAVA_DTO_DEVICE uint64_t trunc_u64_shr(bigval const& v, int n)
{
  if (v.n_words == 0) { return 0ull; }
  int const limb = n >> 6;
  int const bit  = n & 63;
  assert(v.offset >= limb && "shift must be exact");
  uint64_t lo   = 0;
  int const top = v.offset + v.n_words;
  for (int pos = limb; pos < top; ++pos) {
    uint64_t const w = pos >= v.offset ? v.w[pos - v.offset] : 0ull;
    uint64_t const piece =
      bit == 0
        ? w
        : ((w >> bit) |
           (pos + 1 < top && pos + 1 >= v.offset ? v.w[pos + 1 - v.offset] << (64 - bit) : 0ull));
    if (pos == limb) {
      lo = piece;
    } else {
      assert(piece == 0ull && "shift must be exact");
      (void)piece;
    }
  }
  return lo;
}

// Exact bit-length of 5^n (the JDK's N_5_BITS = floor(log2(5^n)) + 1). Larger n
// never reaches the small-path gate: B5 = -decExp with |decExp| > 39 already
// implies huge counts, where the `n * 3` over-approximation stays conservative
// (may only keep the big path).
JAVA_DTO_DEVICE int bits_of_5_pow(int n)
{
  static uint8_t const table[40] = {1,  3,  5,  7,  10, 12, 14, 17, 19, 21, 24, 26, 28, 31,
                                    33, 35, 38, 40, 42, 45, 47, 49, 52, 54, 56, 59, 61, 63,
                                    66, 68, 70, 72, 75, 77, 79, 82, 84, 86, 89, 91};
  return n < 0 || n >= 40 ? n * 3 : table[n];
}

JAVA_DTO_NOINLINE void dtoa_general(int bin_exp,
                                    int64_t fract_unshifted,
                                    int n_fract_bits,
                                    int n_significant_bits,
                                    int n_tiny_bits,
                                    dtoa_digits& out)
{
  // The JDK estimates decExp from the mantissa BEFORE the trailing-zero shift;
  // the shift changes the mantissa's double value and would bias the estimate
  // by up to one digit.
  int const tail_zeros = dto_ctz64(static_cast<uint64_t>(fract_unshifted));
  int64_t const fract  = fract_unshifted >> tail_zeros;
  int dec_exp          = dtoa_estimate_dec_exp(fract_unshifted, bin_exp);
  int B5               = dec_exp < 0 ? -dec_exp : 0;
  int B2               = B5 + n_tiny_bits + bin_exp;
  int S5               = dec_exp > 0 ? dec_exp : 0;
  int S2               = S5 + n_tiny_bits;
  int M5               = B5;
  int M2               = B2 - n_significant_bits;

  B2 -= n_fract_bits - 1;
  int const common = B2 < S2 ? B2 : S2;
  B2 -= common;
  S2 -= common;
  M2 -= common;
  if (n_fract_bits == 1) { --M2; }  // exact powers of 2: the next lower number is half an ulp
  if (M2 < 0) {
    B2 -= M2;
    S2 -= M2;
    M2 = 0;
  }

  // Normalize S so its top limb sits in [2^59, 2^60) (the uint64-limb analogue
  // of getNormalizationBias): every later *10 step stays carry-free, as in the
  // JDK.
  bigval Sval = bi_pow52(static_cast<uint32_t>(S5), static_cast<uint32_t>(S2));
  int const nlz =
    Sval.n_words > 0 ? static_cast<int>(__builtin_clzll(Sval.w[Sval.n_words - 1])) : 64;
  int const shift_bias = nlz < 4 ? 60 + nlz : nlz - 4;
  Sval                 = bi_left_shift(Sval, shift_bias);
  bigval Bval          = bi_mul_pow52(static_cast<uint64_t>(fract),
                             static_cast<uint32_t>(B5),
                             static_cast<uint32_t>(B2 + shift_bias));
  bigval Mval = bi_pow52(static_cast<uint32_t>(M5 + 1), static_cast<uint32_t>(M2 + shift_bias + 1));
  bigval ten_s =
    bi_pow52(static_cast<uint32_t>(S5 + 1), static_cast<uint32_t>(S2 + shift_bias + 1));

  // Replicate the JDK's small-operand gate: under it the flags use the STRICT
  // "b+m > tens" high test; outside it the FDBigInteger path counts equality as
  // high (the two disagree at exact equality and Double.toString output differs
  // for boundary values like the 1e23-pattern class, so the gate must be
  // mirrored, not unified).
  int const b_bits      = n_fract_bits + B2 + bits_of_5_pow(B5);
  int const ten_s_bits  = S2 + 1 + bits_of_5_pow(S5 + 1);
  bool const small_path = b_bits < 64 && ten_s_bits < 64;

  // In the small-operand path the JDK computes every flag in 64-bit
  // two's-complement longs: operands can wrap (b+m past 2^63, m overflowing to
  // <= 0 forces low = high = true, and the tie test (b<<1) - tens wraps too),
  // and the high test is the STRICT "b+m > tens" (equality does not stop). The
  // FDBigInteger path's bignum comparisons are exact and treat equality as
  // high. Both behaviors are observable in Double.toString, so the long-path
  // wraps are replicated rather than unified with the exact tests.
  uint64_t l_b = 0, l_tens = 0;
  uint64_t l_m = 0;
  if (small_path) {
    unsigned __int128 const m128 =
      static_cast<unsigned __int128>(pow5_u128(static_cast<uint32_t>(M5))) << M2;
    // Java long semantics: the multiply wraps modulo 2^64, so it is done in unsigned
    // arithmetic and reinterpreted as signed for the comparisons below.
    l_m = static_cast<uint64_t>(static_cast<int64_t>(static_cast<uint64_t>(m128))) * 10ull;
    // The bigval remainder equals (small-path b) * 2^shift_bias at every step;
    // the right shift is exact, so the long values derive directly from the
    // bignum state.
    l_tens = trunc_u64_shr(ten_s, shift_bias);
  }

  char digits[20];
  int ndigit = 0;
  bool low, high;
  int64_t low_digit_difference;

  // The unrolled first iteration does NOT scale M: the JDK pre-bakes that
  // factor of 10 into `M5 + 1, M2 + shift_bias + 1` (the big path's initial
  // Mval is ten times the long path's m).
  int q = bi_quo_rem10_by(Bval, Sval);
  if (small_path) {
    l_b  = trunc_u64_shr(Bval, shift_bias);
    low  = static_cast<int64_t>(l_b) < static_cast<int64_t>(l_m);
    high = static_cast<int64_t>(l_b + l_m) > static_cast<int64_t>(l_tens);
  } else {
    low  = bi_cmp(Bval, Mval) < 0;
    high = bi_add_cmp(ten_s, Bval, Mval) <= 0;
  }
  if (q == 0 && !high) {
    --dec_exp;  // the estimate was one too high; the leading digit is a zero
  } else {
    digits[ndigit++] = static_cast<char>('0' + q);
  }
  // Double.toString always keeps at least one digit after the '.'.
  if (dec_exp < -3 || dec_exp >= 8) { low = high = false; }
  while (!low && !high) {
    q = bi_quo_rem10_by(Bval, Sval);
    if (small_path) {
      l_b = trunc_u64_shr(Bval, shift_bias);
      l_m *= 10ull;  // Java long semantics: wraps modulo 2^64, unsigned to stay defined
      if (static_cast<int64_t>(l_m) > 0) {
        low  = static_cast<int64_t>(l_b) < static_cast<int64_t>(l_m);
        high = static_cast<int64_t>(l_b + l_m) > static_cast<int64_t>(l_tens);
      } else {
        low = true;  // JDK overflow hack: an overflowed m certainly exceeds b
                     // and 10S - b
        high = true;
      }
    } else {
      bi_mult_by_10(Mval);
      low  = bi_cmp(Bval, Mval) < 0;
      high = bi_add_cmp(ten_s, Bval, Mval) <= 0;
    }
    digits[ndigit++] = static_cast<char>('0' + q);
  }
  if (high && low) {
    low_digit_difference = bi_cmp(bi_left_shift(Bval, 1), ten_s);
  } else {
    low_digit_difference = 0;
  }

  out.first_digit_index = 0;
  out.n_digits          = ndigit;
  out.dec_exponent      = dec_exp + 1;
  for (int i = 0; i < ndigit; ++i) {
    out.digits[i] = digits[i];
  }
  if (high) {
    if (low) {
      if (low_digit_difference == 0) {
        if ((out.digits[out.n_digits - 1] & 1) != 0) { dtoa_round_up(out); }
      } else if (low_digit_difference > 0) {
        dtoa_round_up(out);
      }
    } else {
      dtoa_round_up(out);
    }
  }
}

JAVA_DTO_DEVICE void dtoa_legacy(int bin_exp,
                                 int64_t fract_bits,
                                 int n_significant_bits,
                                 dtoa_digits& out)
{
  assert(fract_bits > 0 && (fract_bits & FRACT_HOB) != 0 && "normalized mantissa expected");
  int const tail_zeros   = dto_ctz64(static_cast<uint64_t>(fract_bits));
  int const n_fract_bits = EXP_SHIFT + 1 - tail_zeros;

  int n_tiny_bits = n_fract_bits - bin_exp - 1;
  if (n_tiny_bits < 0) { n_tiny_bits = 0; }

  // Small-integer fast path (exact long digits). The `3 * n_tiny_bits` term
  // over-approximates N_5_BITS, so the gate admits a subset of the JDK's --
  // every admitted case still satisfies the JDK's own no-overflow budget.
  if (bin_exp <= 62 && bin_exp >= -63) {
    if (n_tiny_bits < 26 && (n_fract_bits + 3 * n_tiny_bits) < 64) {
      if (n_tiny_bits == 0) {
        int insignificant = 0;
        if (bin_exp > n_significant_bits) {
          insignificant = dtoa_insignificant_digits_for_pow2(bin_exp - n_significant_bits - 1);
        }
        int64_t shifted;
        if (bin_exp >= EXP_SHIFT) {
          shifted = fract_bits << (bin_exp - EXP_SHIFT);
        } else {
          shifted = fract_bits >> (EXP_SHIFT - bin_exp);
        }
        dtoa_develop_long_digits(out, 0, static_cast<uint64_t>(shifted), insignificant);
        return;
      }
    }
  }

  dtoa_general(bin_exp, fract_bits, n_fract_bits, n_significant_bits, n_tiny_bits, out);
}

// Render `value` as Java `Double.toString`. `out` needs at most 26 bytes.
// Specials are NOT handled here (the JSON wrappers own them). Returns the byte
// count.
JAVA_DTO_DEVICE int dtoa_java(double value, char* const out)
{
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(double));
  bool const is_negative = (bits >> 63) != 0;
  uint64_t const fract   = bits & static_cast<uint64_t>(SIGNIF_BIT_MASK);
  int const bin_exp_raw  = static_cast<int>((bits >> EXP_SHIFT) & 0x7ffull);
  dtoa_digits dig{};

  if (fract == 0ull && bin_exp_raw == 0) {  // zero
    if (is_negative) { out[0] = '-'; }
    int const b = is_negative ? 1 : 0;
    out[b]      = '0';
    out[b + 1]  = '.';
    out[b + 2]  = '0';
    return b + 3;
  }
  if (bin_exp_raw == 0) {  // subnormal: normalize (JDK: binExp = 1 - shift, then -= EXP_BIAS)
    int const lead  = static_cast<int>(__builtin_clzll(fract));
    int const shift = lead - (63 - EXP_SHIFT);
    dtoa_legacy(1 - shift - EXP_BIAS, static_cast<int64_t>(fract) << shift, 64 - lead, dig);
  } else {
    dtoa_legacy(
      bin_exp_raw - EXP_BIAS, static_cast<int64_t>(fract | FRACT_HOB), EXP_SHIFT + 1, dig);
  }

  int i = 0;
  if (is_negative) { out[i++] = '-'; }
  int const dec_exp = dig.dec_exponent;
  if (dec_exp > 0 && dec_exp < 8) {  // plain form without leading zeros
    int char_length = dig.n_digits < dec_exp ? dig.n_digits : dec_exp;
    for (int k = 0; k < char_length; ++k) {
      out[i++] = dig.digits[k];
    }
    if (char_length < dec_exp) {
      for (int k = char_length; k < dec_exp; ++k) {
        out[i++] = '0';
      }
      out[i++] = '.';
      out[i++] = '0';
    } else {
      out[i++] = '.';
      if (char_length < dig.n_digits) {
        for (int k = char_length; k < dig.n_digits; ++k) {
          out[i++] = dig.digits[k];
        }
      } else {
        out[i++] = '0';
      }
    }
  } else if (dec_exp <= 0 && dec_exp > -3) {  // plain form with leading zeros
    out[i++] = '0';
    out[i++] = '.';
    for (int k = 0; k < -dec_exp; ++k) {
      out[i++] = '0';
    }
    for (int k = 0; k < dig.n_digits; ++k) {
      out[i++] = dig.digits[k];
    }
  } else {  // computerized scientific notation
    out[i++] = dig.digits[0];
    out[i++] = '.';
    if (dig.n_digits > 1) {
      for (int k = 1; k < dig.n_digits; ++k) {
        out[i++] = dig.digits[k];
      }
    } else {
      out[i++] = '0';
    }
    out[i++] = 'E';
    int e;
    if (dec_exp <= 0) {
      out[i++] = '-';
      e        = -dec_exp + 1;
    } else {
      e = dec_exp - 1;
    }
    if (e <= 9) {
      out[i++] = static_cast<char>('0' + e);
    } else if (e <= 99) {
      out[i++] = static_cast<char>('0' + e / 10);
      out[i++] = static_cast<char>('0' + e % 10);
    } else {
      out[i++] = static_cast<char>('0' + e / 100);
      e %= 100;
      out[i++] = static_cast<char>('0' + e / 10);
      out[i++] = static_cast<char>('0' + e % 10);
    }
  }
  return i;
}

//===== decimal -> binary: exact single-rounding conversion =====

// value = D * 10^E with D the exact decimal mantissa (leading/trailing zeros
// trimmed). The gate split bounds the two exact shapes:
//   E >= 0: D <= 309 digits (<= 17 limbs); value = D * 5^E * 2^E, the 5^E
//   multiply exact in
//           BI_CAP limbs, then ONE rounding.
//   E < 0:  D <= 1000 digits (<= 52 limbs) and 5^-E <= 5^1325 (<= 48 limbs);
//   value =
//           D / (5^-E * 2^-E), computed as an aligned long division with a
//           55-bit quotient head plus a remainder-derived sticky bit, then ONE
//           rounding.
// `pack53` performs that single round-to-nearest-even step -- exactly the
// result Java's `Double.parseDouble` produces, because its own bignum
// correction loop exists only to reach the correctly rounded value.

JAVA_DTO_TABLE uint64_t const POW10_U64[20] = {1ull,
                                               10ull,
                                               100ull,
                                               1000ull,
                                               10000ull,
                                               100000ull,
                                               1000000ull,
                                               10000000ull,
                                               100000000ull,
                                               1000000000ull,
                                               10000000000ull,
                                               100000000000ull,
                                               1000000000000ull,
                                               10000000000000ull,
                                               100000000000000ull,
                                               1000000000000000ull,
                                               10000000000000000ull,
                                               100000000000000000ull,
                                               1000000000000000000ull,
                                               10000000000000000000ull};

// Round-to-nearest-even of x / 2^sh (sh >= 1) with `sticky` OR-ed into the
// shifted-out bits (an exact tie stays a tie only when sticky == 0).
JAVA_DTO_DEVICE uint64_t rhe_shift(uint64_t const x, int const sh, uint64_t const sticky)
{
  uint64_t const q     = x >> sh;
  uint64_t const rest  = x & ((1ull << sh) - 1ull);
  uint64_t const guard = (x >> (sh - 1)) & 1ull;
  if (guard == 0ull) { return q; }
  return q + ((rest != 0ull || sticky != 0ull) ? 1ull : (q & 1ull));
}

// Encode the FINAL correctly-rounded 53-bit significand (s53 in [2^52, 2^53),
// sign excluded) of value = s53 * 2^(bexp+1) as IEEE double bits. Callers
// resolve every rounding decision (including exact ties to even) before
// calling; this is pure formatting.
JAVA_DTO_NOINLINE uint64_t pack53(uint64_t const s53, int64_t const bexp)
{
  assert(s53 >= (1ull << 52) && s53 < (1ull << 53) && "53-bit significand expected");
  int64_t b = bexp + 53;  // value = (s53 / 2^52) * 2^b = s53 * 2^(bexp+1)
  if (b >= 0x400) { return 0x7ff0000000000000ull; }  // infinity
  if (b >= -1022) { return (static_cast<uint64_t>(b + 1023) << 52) | (s53 & ~(1ull << 52)); }
  // Subnormal target: value = s53 * 2^(bexp+1) = s53 * 2^(b - 52) on the
  // 2^-1074 grid; the mantissa = rhe(value / 2^-1074) = rhe(s53 * 2^(b +
  // 1022)), sh = -(b + 1022) in [1, 52] for b in [-1075, -1023).
  int64_t const sh = -(b + 1022);
  if (sh > 64) { return 0ull; }
  uint64_t const p = rhe_shift(s53, static_cast<int>(sh), 0ull);
  return p;  // rhe keeps it <= 2^52 - 1 for in-range sh; a carry here means b
             // was >= -1022
}

// Extract the top 54 bits of num * 2^e2 (num an exact non-negative integer) as
// a round-to-odd-encoded significand; sets *bexp so value = sig54 * 2^bexp.
JAVA_DTO_NOINLINE uint64_t bi_extract54(bigval const& num, int64_t const e2, int64_t* const bexp)
{
  int const nb = bi_bitlen(num);
  *bexp        = e2 + nb - 54;  // value = g * 2^bexp + frac, g = floor(value / 2^bexp), 54 bits
  if (nb < 54) {
    return static_cast<uint64_t>(num.w[0]) << (54 - nb);  // exact value, no rounding
  }
  if (nb == 54) {
    // The value is exact at 54 bits: num's bit 0 drops. num odd is an exact
    // midpoint tie (round to even); num even divides out exactly.
    uint64_t const num_v = static_cast<uint64_t>(num.w[0]);
    uint64_t const m     = num_v >> 1;
    uint64_t const keep  = (num_v & 1ull) != 0ull ? m + (m & 1ull) : m;
    if (keep >= (1ull << 53)) {  // rounding carry into the next binade
      *bexp += 1;
      return 1ull << 53;  // keep = 2^52 after the fold: sig54 = 2^53
    }
    return keep << 1;
  }
  int const drop_total = nb - 54;
  int const limb_drop  = drop_total / 64;
  int const bit_drop   = drop_total % 64;
  // Window = bits [drop_total, nb) of num as a 54-bit integer (spans at most
  // two limbs).
  __uint128_t const window_src =
    (static_cast<__uint128_t>(limb_drop + 1 < num.n_words ? num.w[limb_drop + 1] : 0ull) << 64) |
    num.w[limb_drop];
  __uint128_t const window = window_src >> bit_drop;
  uint64_t const g         = static_cast<uint64_t>(window & 0x3fffffffffffffull);
  // Fraction below the window: shifted-out window bits plus every limb below
  // it.
  bool const frac_nonzero = (window >> 54) != 0 ||
                            (window_src & ((static_cast<__uint128_t>(1) << bit_drop) - 1)) != 0 ||
                            [&] {
                              for (int i = 0; i < limb_drop; ++i) {
                                if (num.w[i] != 0ull) { return true; }
                              }
                              return false;
                            }();
  uint64_t const m = g >> 1;
  // g odd with a nonzero fraction is above the midpoint: round up. g odd with a
  // zero fraction is an exact tie: to-even. g even: below the midpoint (frac <
  // half always).
  uint64_t const keep = (g & 1ull) == 0ull ? m : (frac_nonzero ? m + 1ull : m + (m & 1ull));
  if (keep >= (1ull << 53)) {  // rounding carry into the next binade
    *bexp += 1;
    return 1ull << 53;  // keep = 2^52 after the fold: sig54 = 2^53
  }
  return keep << 1;
}

// Correctly rounded bits (sign excluded) of value = num * 2^e2 for an exact
// integer num.
JAVA_DTO_NOINLINE uint64_t bi_mul_round53(bigval const& num, int64_t const e2)
{
  int64_t bexp;
  uint64_t const sig54 = bi_extract54(num, e2, &bexp);
  return pack53(sig54 >> 1, bexp);
}

// Correctly rounded bits (sign excluded) of value = num / den * 2^e2 (num, den
// exact positive integers). Aligns the operands so the quotient head holds 55
// bits, long-divides, and round-to-odd encodes the remainder before the single
// rounding in `pack53`.
JAVA_DTO_NOINLINE uint64_t bi_div_round53(bigval const& num, bigval const& den, int64_t const e2)
{
  int const num_bits = bi_bitlen(num);
  int const den_bits = bi_bitlen(den);
  int const skew     = num_bits - den_bits;  // num/den lies in [2^(skew-1), 2^(skew+1))
  // One aggregate workspace for all simultaneously-live bigints: keeping them
  // members of a single struct defeats the nvcc 12.9-13.0 stack-coloring bug
  // that would otherwise alias a returned-shift temporary onto the live `lhs`
  // and corrupt the midpoint compare (off-by-one-ULP rounds, e.g. `1e-24`).
  struct {
    bigval n;
    bigval d;
    bigval r;
    bigval lhs;
    bigval rhs;
  } ws{};
  int64_t bexp_div;  // value = (q + r/den) * 2^bexp_div with q = floor(n/d), r
                     // the remainder
  if (skew >= 54) {
    ws.n     = num;
    ws.d     = bi_left_shift(den, skew - 54);
    bexp_div = e2 + skew - 54;  // value = q * 2^(e2+skew-54): q = num / (den << (skew-54))
  } else {
    ws.n     = bi_left_shift(num, 54 - skew);
    ws.d     = den;
    bexp_div = e2 + skew - 54;
  }
  // MSB-first restoring division: q = floor(n / d) exactly, r the final
  // remainder.
  uint64_t q       = 0;
  int const n_bits = bi_bitlen(ws.n);
  for (int i = n_bits - 1; i >= 0; --i) {
    ws.r               = bi_left_shift(ws.r, 1);
    uint64_t const bit = bi_bit(ws.n, i);
    if (bit != 0ull) {
      ws.r.w[0] |= bit;
      if (ws.r.n_words == 0) { ws.r.n_words = 1; }
    }
    bi_trim(ws.r);
    if (bi_cmp(ws.r, ws.d) >= 0) {
      ws.r = bi_sub(ws.r, ws.d);
      q    = (q << 1) | 1ull;
    } else {
      q = q << 1;
    }
  }
  // Round the quotient head into the final 53-bit significand. The kept window
  // drops s = q_bits - 54 low bits of q plus the fractional remainder r/den;
  // compare (dropped * den + r) against den * 2^(s-1) exactly to place the
  // value against the midpoint, ties to even.
  int const q_bits       = 64 - __builtin_clzll(q);
  int const s            = q_bits - 53;  // keep = round(q / 2^s) lands in [2^52, 2^53)
  uint64_t const m       = q >> s;
  uint64_t const dropped = q & ((1ull << s) - 1ull);
  // dropped * den + r  vs  den << (s-1)
  ws.lhs = ws.r;
  if (dropped != 0ull) {
    ws.rhs = ws.d;
    bi_mul_add_me(ws.rhs, dropped, 0);
    ws.lhs = bi_add(ws.rhs, ws.r);
  }
  ws.rhs        = bi_left_shift(ws.d, s - 1);
  int const c   = bi_cmp(ws.lhs, ws.rhs);
  uint64_t keep = (c > 0) ? (m + 1ull) : (c < 0 ? m : m + (m & 1ull));
  int64_t bexp  = bexp_div + q_bits - 54;
  if (keep >= (1ull << 53)) {  // rounding carry into the next binade
    keep = 1ull << 52;
    bexp += 1;
  }
  // Subnormal target: the intermediate 53-bit rounding of the quotient head can
  // land on a subnormal-grid tie, and re-rounding that would double-round
  // (the 2.2250738585072011 e-308 class). Round the EXACT value (q + r/den) *
  // 2^(bexp_div + 1074) once, directly.
  if (bexp + 53 < -1022) {
    int const sh_neg = static_cast<int>(-(bexp_div + 1074));
    assert(sh_neg >= 1 && "subnormal alignment bounds");
    ws.lhs = ws.d;
    bi_mul_add_me(ws.lhs, q, 0);    // ws.lhs = q * den
    ws.lhs = bi_add(ws.lhs, ws.r);  // ws.lhs = q*den + r: the exact numerator over (den << sh_neg)
    bigval const bb = bi_left_shift(ws.d, sh_neg);
    bigval qt       = bi_div_qr(ws.lhs, bb, &ws.lhs);  // ws.lhs becomes the remainder
    assert(qt.n_words <= 1 && "subnormal mantissa fits one limb");
    uint64_t mant   = qt.n_words == 1 ? qt.w[0] : 0ull;
    bigval const r2 = bi_left_shift(ws.lhs, 1);
    int const c2    = bi_cmp(r2, bb);
    if (c2 > 0) {
      mant += 1ull;
    } else if (c2 == 0) {
      mant += mant & 1ull;
    }
    if (mant >= (1ull << 52)) { return 1ull << 52; }  // exact carry to the minimum normal
    return mant;                                      // 0 => underflow to zero
  }
  return pack53(keep,
                bexp);  // value = s53 * 2^(bexp+1) = the rounded quotient head scaled
}

// Ceiling division of positive 64-bit operands.
JAVA_DTO_DEVICE int64_t ceil_div64(int64_t const a, int64_t const b) { return (a + b - 1) / b; }

// Over-approximates log2(5) (2.3219280948...): the bit-capacity gate must never
// under-estimate `e10 * log2(5)`, and the <=1-bit excess of this rational can
// only reject values >= 2^3583 (~10^1078), which Java renders +/-Infinity
// anyway.
constexpr int64_t LOG2_5_NUM9 = 2321928095;  // ceil(log2(5) * 10^9)

// Parse the strict JSON number spelling in [begin, end) into the exact double
// Java's `Double.parseDouble` produces for it. The grammar was validated by the
// tokenizer; this re-scan only walks digits and mirrors the JDK scanner's zero
// bookkeeping.
JAVA_DTO_NOINLINE bool parse_decimal_java(char const* const begin,
                                          char const* const end,
                                          double* const out)
{
  bool neg      = false;
  char const* p = begin;
  if (p != end && *p == '-') {
    neg = true;
    ++p;
  }

  // JDK scanner bookkeeping: leading zeros (before any nonzero digit, across
  // the point), significant digits, trailing zeros, and the position-adjusted
  // decimal point.
  int64_t pos         = 0;
  int64_t n_lead_zero = 0;
  bool saw_point      = false;
  int64_t dec_pt      = 0;
  for (; p != end; ++p, ++pos) {
    char const c = *p;
    if (c == '0') {
      ++n_lead_zero;
    } else if (c == '.') {
      assert(!saw_point && "single '.' guaranteed by the tokenizer");
      saw_point = true;
      dec_pt    = pos;
    } else {
      break;
    }
  }
  char digits[1100];
  int n_digits     = 0;
  int n_trail_zero = 0;
  for (; p != end; ++p, ++pos) {
    char const c = *p;
    if (c >= '0' && c <= '9') {
      assert(n_digits < 1100 && "digit cap: the engine rejects past 1000 before this runs");
      digits[n_digits++] = c;
      n_trail_zero       = (c == '0') ? n_trail_zero + 1 : 0;
    } else if (c == '.') {
      assert(!saw_point && "single '.' guaranteed by the tokenizer");
      saw_point = true;
      dec_pt    = pos;
    } else {
      break;
    }
  }
  n_digits -= n_trail_zero;
  int64_t dec_exp =
    saw_point ? (dec_pt - n_lead_zero) : static_cast<int64_t>(n_digits + n_trail_zero);
  if (p != end) {  // at 'e'/'E'
    ++p;
    int64_t exp_sign = 1;
    int64_t exp_val  = 0;
    if (p != end && (*p == '+' || *p == '-')) {
      exp_sign = (*p == '-') ? -1 : 1;
      ++p;
    }
    for (; p != end; ++p) {
      char const c = *p;
      assert(c >= '0' && c <= '9' && "exponent digits guaranteed by the tokenizer");
      exp_val = exp_val * 10 + (c - '0');
      if (exp_val > 100000) {
        exp_val = 100000;
        break;
      }  // saturate: far outside double range
    }
    dec_exp += exp_sign * exp_val;
  }

  if (n_digits == 0) {  // zero with any exponent
    double const z = neg ? -0.0 : 0.0;
    std::memcpy(out, &z, sizeof(double));
    return true;
  }

  // Capacity pre-gate: the 56-limb bignum below cannot represent
  // `num * 5^|e10|` when |e10| is far past double range, so gate on the
  // well-known decimal range before any bignum work. A nonzero value is
  // `0.<digits> * 10^dec_exp`, so `dec_exp > 309` is already beyond finite
  // double range independently of the digit count -- every lexeme with
  // `dec_exp > MAX_DECIMAL_EXPONENT + 1` resolves to +/-Infinity (the same
  // result Java produces) without ever touching the bignum.
  if (dec_exp > MAX_DECIMAL_EXPONENT + 1) {
    // Positive infinity's bits: the same pattern the rounding helpers emit.
    uint64_t const inf_bits = 0x7ff0000000000000ull | (neg ? 0x8000000000000000ull : 0ull);
    std::memcpy(out, &inf_bits, sizeof(double));
    return true;
  }
  if (dec_exp < MIN_DECIMAL_EXPONENT) {
    double const z = neg ? -0.0 : 0.0;
    std::memcpy(out, &z, sizeof(double));
    return true;
  }

  // Exact mantissa as a bignum, ingested 19 digits at a time.
  bigval num{};
  {
    int start = 0;
    while (start < n_digits) {
      int const take = (n_digits - start > 19) ? 19 : (n_digits - start);
      uint64_t chunk = 0;
      for (int i = 0; i < take; ++i) {
        chunk = chunk * 10ull + static_cast<uint64_t>(digits[start + i] - '0');
      }
      if (start == 0) {
        num.w[0]    = chunk;
        num.n_words = 1;
      } else {
        bi_mul_add_me(num, POW10_U64[take], chunk);
      }
      start += take;
    }
    bi_trim(num);
  }
  int64_t const e10 = dec_exp - n_digits;  // value = num * 10^e10

  uint64_t bits;
  if (e10 >= 0) {
    // value = num * 5^e10 * 2^e10: exact multiply into the bignum, then one
    // rounding.
    // Bit-capacity gate: the product `num * 5^e10` must fit BI_CAP limbs
    // before the multiply runs. The dec_exp pre-gate above bounds the
    // reachable products far below BI_CAP (e10 >= 0 implies n_digits <=
    // dec_exp <= 309, so the product stays under ~1800 bits); the gate stays
    // as a belt-and-braces guard for the multiply.
    // bitlen(num) lower-bounds the value (value >= 2^(bitlen-1) * 5^e10 >=
    // 2^(bitlen-1+2.32*e10-1)), so everything this gate rejects renders
    // +/-Infinity in Java (value > 2^3583 ~ 10^1078, far beyond the max
    // double) -- nothing finitely renderable can be over-rejected.
    if (static_cast<int64_t>(bi_bitlen(num)) + ceil_div64(e10 * LOG2_5_NUM9, 1000000000) >
        BI_CAP * 64) {
      uint64_t const inf_bits = 0x7ff0000000000000ull | (neg ? 0x8000000000000000ull : 0ull);
      std::memcpy(out, &inf_bits, sizeof(double));
      return true;
    }
    bigval scaled = num;
    uint32_t rem5 = static_cast<uint32_t>(e10);
    while (rem5 > 0) {
      uint32_t const k = rem5 > 22u ? 22u : rem5;
      rem5 -= k;
      bi_mul_add_me(scaled, POW5_CHUNK[k], 0);  // addend 0: pure multiply
    }
    bits = bi_mul_round53(scaled, e10);
  } else {
    bigval const den = bi_pow52(static_cast<uint32_t>(-e10), 0);
    bits             = bi_div_round53(num, den, e10);
  }
  if (neg) { bits |= 0x8000000000000000ull; }
  std::memcpy(out, &bits, sizeof(double));
  return true;
}

// Fast-path shape gate for the raw-map float renderer: decides between the bignum engine and
// the legacy `ftos_converter` render of a directly-constructed value, from lexeme shape alone,
// with no bignum work. True only when the lexeme's exact value is `M * 10^E` with M exact in
// double (significant mantissa digits <= 15: M < 2^53) and 10^E exact (|E| <= 22: 5^22 < 2^53;
// E = +23 is the 1e23/Schubfach render class, E <= -24 the recorded 1e-24 parse-loss class).
// The caller then computes round(M * 10^E) with one table multiply/divide of exact operands --
// Java's correctly rounded parse bits by construction. Outside the zone (deep mantissas, the
// 1e23-class, the 1e-24-and-below inexact-scale band, subnormal/overflow boundaries) the
// bignum engine must run; everything ambiguous routes there. The render divergence left inside
// the zone is the user-accepted legacy-vs-shortest-repr class (oracle-enumerated). *mant
// returns the significant mantissa (0 for an all-zero lexeme, which both engines render +/-0.0
// for any exponent), *dexp the scale exponent in [-22, 22]. The scan mirrors
// `parse_decimal_java`'s bookkeeping exactly (leading-zero run, position-adjusted point,
// explicit exponent with the same saturation).
JAVA_DTO_DEVICE bool ftos_fast_path(char const* begin, char const* end, uint64_t* mant, int* dexp)
{
  char const* p = begin;
  if (p != end && *p == '-') { ++p; }
  int64_t pos         = 0;
  int64_t n_lead_zero = 0;
  bool saw_point      = false;
  int64_t dec_pt      = 0;
  for (; p != end; ++p, ++pos) {
    char const c = *p;
    if (c == '0') {
      ++n_lead_zero;
    } else if (c == '.') {
      saw_point = true;
      dec_pt    = pos;
    } else {
      break;
    }
  }
  uint64_t m       = 0;
  int n_digits     = 0;
  int n_trail_zero = 0;
  for (; p != end; ++p, ++pos) {
    char const c = *p;
    if (c >= '0' && c <= '9') {
      if (n_digits < 16) { m = m * 10ull + static_cast<uint64_t>(c - '0'); }
      ++n_digits;
      n_trail_zero = (c == '0') ? n_trail_zero + 1 : 0;
    } else if (c == '.') {
      saw_point = true;
      dec_pt    = pos;
    } else {
      break;
    }
  }
  int const sig   = n_digits - n_trail_zero;
  int64_t dec_exp = saw_point ? (dec_pt - n_lead_zero) : static_cast<int64_t>(n_digits);
  if (p != end) {  // 'e'/'E'
    ++p;
    int64_t exp_sign = 1;
    int64_t exp_val  = 0;
    if (p != end && (*p == '+' || *p == '-')) {
      exp_sign = (*p == '-') ? -1 : 1;
      ++p;
    }
    for (; p != end; ++p) {
      char const c = *p;
      if (c < '0' || c > '9') { return false; }
      exp_val = exp_val * 10 + (c - '0');
      if (exp_val > 100000) { break; }  // saturated: far outside the zone, like the parse scan
    }
    if (p != end) { return false; }
    dec_exp += exp_sign * exp_val;
  }
  if (m == 0) {  // all-zero mantissa: both engines produce +/-0.0 for any exponent
    *mant = 0;
    *dexp = 0;
    return true;
  }
  int64_t const e10 = dec_exp - sig;
  if (sig > 15 || e10 < -22 || e10 > 22) { return false; }
  // Drop the trailing zeros the bignum parse also drops; with sig <= 15 and digits past the
  // 16-digit accumulation window, at least one trailing zero sits inside the window.
  int const tz_m = n_digits <= 16 ? n_trail_zero : n_trail_zero - (n_digits - 16);
  if (tz_m > 0) { m /= POW10_U64[tz_m]; }
  *mant = m;
  *dexp = static_cast<int>(e10);
  return true;
}

// Render `value` the way the raw-map float path must: finite values exactly as
// Java `Double.toString` (unquoted), NaN/Infinity as the QUOTED JSON forms
// "NaN", "Infinity",
// "-Infinity" (matching how the non-numeric path renders specials). `out ==
// nullptr` is a size query: the value renders into a scratch buffer and only
// the length returns. Returns the byte count; `out` (when non-null) needs at
// most 26 bytes.
JAVA_DTO_DEVICE int dtoa_java_json(double value, char* const out)
{
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(double));
  bool const is_nan = (bits & 0x7ff0000000000000ull) == 0x7ff0000000000000ull &&
                      (bits & 0x000fffffffffffffull) != 0ull;
  bool const is_inf = (bits & 0x7fffffffffffffffull) == 0x7ff0000000000000ull;
  if (is_nan || is_inf) {
    bool const neg = (bits >> 63) != 0;
    if (is_nan) {
      if (out != nullptr) { std::memcpy(out, "\"NaN\"", 5); }
      return 5;
    }
    if (neg) {
      if (out != nullptr) { std::memcpy(out, "\"-Infinity\"", 11); }
      return 11;
    }
    if (out != nullptr) { std::memcpy(out, "\"Infinity\"", 10); }
    return 10;
  }
  if (out != nullptr) { return dtoa_java(value, out); }
  char scratch[26];
  return dtoa_java(value, scratch);
}

}  // namespace dto_java
}  // namespace spark_rapids_jni
