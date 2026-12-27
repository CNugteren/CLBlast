
// =================================================================================================
// This file is part of the CLBlast project. Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file provides simple conversion operations between fp16 (half) and fp32 (float).
//
// This file is pure C99.
//
// =================================================================================================

#ifndef CLBLAST_HALF_H_
#define CLBLAST_HALF_H_

#include <stdint.h>
#include <string.h>

// =================================================================================================

// The host data-type for half-precision floating-point (16-bit) is based on the `cl_half` OpenCL
// type, which is a typedef for unsigned short.
typedef unsigned short half;

// =================================================================================================

// Converts an IEEE-compliant single-precision value to half-precision floating-point. This function
// applies simple truncation (round toward zero, with overflows set to infinity) and maps every
// float32 NaN to a quiet fp16 NaN with sign preserved.
static half FloatToHalf(const float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;

  // abs_bits <= 0x7FFFFFFF and all thresholds <= 0x7F800000, so bit 31 of the unsigned difference
  // gives an exact branchless 0/1 predicate that expands to an all-0 / all-1 mask via (0u - bit).
  // Thresholds: 0x38800000 = 2^-14 (min fp16 normal), 0x47800000 = 2^16 (overflow), 0x7F800000 = Inf.
  const uint32_t m_lt_norm = 0u - ((abs_bits - 0x38800000u) >> 31);
  const uint32_t m_lt_ovf = 0u - ((abs_bits - 0x47800000u) >> 31);
  const uint32_t m_is_nan = 0u - ((0x7F800000u - abs_bits) >> 31);

  // Subnormals and underflow (abs_bits < 2^-14): add 24 to the float32 exponent (0x0C000000 = 24 << 23),
  // mapping [0, 2^-24) into [2^-103, 1.0) and [2^-24, 2^-14) into [1.0, 1024.0). Converting to int32_t
  // truncates toward zero to the exact fp16 subnormal payload in [0, 1023] without subnormal stalls.
  const uint32_t scaled_bits = (abs_bits + 0x0C000000u) & m_lt_norm;
  float scaled_f;
  memcpy(&scaled_f, &scaled_bits, sizeof(scaled_f));
  const uint32_t sub_val = (uint32_t)(int32_t)scaled_f;

  // Normals (2^-14 <= |x| < 2^16): re-bias exponent by -112 (0x38000000 = 112 << 23) and truncate 13 bits.
  // Overflow and Inf map to 0x7C00; NaNs set the quiet bit (0x0200) so low-payload NaNs never become Inf.
  const uint32_t shifted = (abs_bits - 0x38000000u) >> 13;
  const uint32_t fin_val = (sub_val | (shifted & ~m_lt_norm)) & m_lt_ovf;
  const uint32_t ovf_val = (~m_lt_ovf & 0x7C00u) | (m_is_nan & (0x0200u | (shifted & 0x03FFu)));

  return (half)(sign | fin_val | ovf_val);
}

// Converts a half-precision value to IEEE-compliant single-precision floating-point.
static float HalfToFloat(const half value) {
  const uint32_t h = value;
  const uint32_t sign = (h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;

  // Zero and subnormals (exp == 0): mant * 2^-24 is exact in float32 for all mant in [0, 1023]
  // under every IEEE-754 rounding mode (5.9604644775390625e-8f == 2^-24 == 0x33800000).
  const float sub_f = (float)mant * 5.9604644775390625e-8f;
  uint32_t sub_bits;
  memcpy(&sub_bits, &sub_f, sizeof(sub_bits));

  // Normals (1 <= exp <= 30): re-bias exponent by +112; Inf/NaN (exp == 31): exponent 255 (0x7F800000).
  const uint32_t m_zero = 0u - ((exp - 1u) >> 31);
  const uint32_t m_inf = 0u - ((30u - exp) >> 31);
  const uint32_t norm_bits = ((exp + 112u) << 23) | (m_inf & 0x7F800000u) | (mant << 13);
  const uint32_t fbits = sign | (sub_bits & m_zero) | (norm_bits & ~m_zero);

  float out;
  memcpy(&out, &fbits, sizeof(out));
  return out;
}

// =================================================================================================

// CLBLAST_HALF_H_
#endif
