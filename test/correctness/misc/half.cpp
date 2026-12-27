
// =================================================================================================
// This file is part of the CLBlast project. Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file contains unit tests for the fp16 <-> fp32 conversion functions in clblast_half.h.
//
// =================================================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>

#include "clblast_half.h"

namespace clblast {
namespace {
// =================================================================================================

uint32_t FloatToBits(const float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float BitsToFloat(const uint32_t bits) {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

uint32_t ReferenceHalfToFloatBits(const half value) {
  const uint32_t h = value;
  const uint32_t sign = (h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) {
      return sign;
    }
    const float sub = std::ldexp(static_cast<float>(mant), -24);
    return sign | FloatToBits(sub);
  }
  if (exp == 31u) {
    return sign | 0x7F800000u | (mant << 13);
  }
  return sign | ((exp + 112u) << 23) | (mant << 13);
}

// =================================================================================================

size_t TestFloatToHalfEdges() {
  struct Case {
    uint32_t in_bits;
    half expected;
  };
  const Case cases[] = {
      // Signed zero and float32 subnormals
      {0x00000000u, 0x0000u},
      {0x80000000u, 0x8000u},
      {0x00000001u, 0x0000u},
      {0x007FFFFFu, 0x0000u},
      {0x80000001u, 0x8000u},
      // Underflow boundary (< 2^-24)
      {0x337FFFFFu, 0x0000u},
      {0xB37FFFFFu, 0x8000u},
      // Subnormal range (2^-24 <= |x| < 2^-14) with truncation toward zero
      {0x33800000u, 0x0001u},
      {0x33FFFFFFu, 0x0001u},
      {0xB3800000u, 0x8001u},
      {0x34000000u, 0x0002u},
      {0x34400000u, 0x0003u},
      {0x387FBFFFu, 0x03FEu},
      {0x387FC000u, 0x03FFu},
      {0x387FFFFFu, 0x03FFu},
      {0xB87FFFFFu, 0x83FFu},
      // Normal range (2^-14 <= |x| < 2^16) with truncation toward zero
      {0x38800000u, 0x0400u},
      {0xB8800000u, 0x8400u},
      {0x39002000u, 0x0801u},
      {0x3F800000u, 0x3C00u},
      {0x3F801FFFu, 0x3C00u},
      {0x3F802000u, 0x3C01u},
      {0xC0000000u, 0xC000u},
      {0x477FE000u, 0x7BFFu},
      {0x477FFFFFu, 0x7BFFu},
      {0xC77FFFFFu, 0xFBFFu},
      // Overflow to +/-Inf (|x| >= 2^16) and +/-Inf
      {0x47800000u, 0x7C00u},
      {0x47802000u, 0x7C00u},
      {0xC7800000u, 0xFC00u},
      {0x7F7FFFFFu, 0x7C00u},
      {0xFF7FFFFFu, 0xFC00u},
      {0x7F800000u, 0x7C00u},
      {0xFF800000u, 0xFC00u},
      // Quiet NaNs preserve sign and top payload bits
      {0x7FC00000u, 0x7E00u},
      {0xFFC00000u, 0xFE00u},
      {0x7FFFFFFFu, 0x7FFFu},
      {0xFFFFFFFFu, 0xFFFFu},
  };

  size_t errors = 0;
  for (const auto& c : cases) {
    const half got = FloatToHalf(BitsToFloat(c.in_bits));
    if (got != c.expected) {
      std::fprintf(stderr, "* ERROR: FloatToHalf(0x%08x) = 0x%04x, expected 0x%04x\n", c.in_bits, got, c.expected);
      ++errors;
    }
  }
  return errors;
}

size_t TestFloatToHalfNanPreservation() {
  size_t errors = 0;
  // Every float32 NaN whose top 10 mantissa bits are zero (low 13 bits non-zero)
  // must map to an fp16 NaN (never +/-Inf) and preserve its sign bit.
  for (uint32_t sign = 0u; sign <= 1u; ++sign) {
    const uint32_t f32_base = (sign << 31) | 0x7F800000u;
    const uint16_t f16_sign = static_cast<uint16_t>(sign << 15);
    for (uint32_t low = 1u; low < 0x2000u; ++low) {
      const uint32_t bits = f32_base | low;
      const half h = FloatToHalf(BitsToFloat(bits));
      const bool is_nan = ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u);
      const bool sign_ok = (h & 0x8000u) == f16_sign;
      if (!is_nan || !sign_ok) {
        if (errors < 8u) {
          std::fprintf(stderr, "* ERROR: FloatToHalf(NaN 0x%08x) = 0x%04x (corrupted to non-NaN or wrong sign)\n", bits,
                       h);
        }
        ++errors;
      }
    }
  }
  // Also spot-check signaling NaNs with high payload bits set
  const uint32_t extra_nans[] = {0x7F802000u, 0xFF802000u, 0x7FBFFFFFu, 0xFFBFFFFFu};
  for (const uint32_t bits : extra_nans) {
    const half h = FloatToHalf(BitsToFloat(bits));
    const bool is_nan = ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u);
    const bool sign_ok = ((h >> 15) & 1u) == ((bits >> 31) & 1u);
    if (!is_nan || !sign_ok) {
      std::fprintf(stderr, "* ERROR: FloatToHalf(NaN 0x%08x) = 0x%04x\n", bits, h);
      ++errors;
    }
  }
  return errors;
}

size_t TestHalfToFloatAndRoundTrip() {
  size_t errors = 0;
  for (uint32_t v = 0u; v < 65536u; ++v) {
    const auto h = static_cast<half>(v);
    const float f = HalfToFloat(h);
    const uint32_t got_bits = FloatToBits(f);
    const uint32_t exp_bits = ReferenceHalfToFloatBits(h);
    if (got_bits != exp_bits) {
      if (errors < 8u) {
        std::fprintf(stderr, "* ERROR: HalfToFloat(0x%04x) = 0x%08x, expected 0x%08x\n", v, got_bits, exp_bits);
      }
      ++errors;
    }
    const half rt = FloatToHalf(f);
    const bool is_snan = ((v & 0x7C00u) == 0x7C00u) && ((v & 0x03FFu) != 0u) && ((v & 0x0200u) == 0u);
    if (is_snan) {
      const bool rt_is_nan = ((rt & 0x7C00u) == 0x7C00u) && ((rt & 0x03FFu) != 0u);
      const bool sign_ok = (rt & 0x8000u) == (v & 0x8000u);
      if (!rt_is_nan || !sign_ok) {
        if (errors < 8u) {
          std::fprintf(stderr, "* ERROR: RoundTrip(sNaN 0x%04x) = 0x%04x\n", v, rt);
        }
        ++errors;
      }
    } else if (rt != h) {
      if (errors < 8u) {
        std::fprintf(stderr, "* ERROR: RoundTrip(0x%04x) = 0x%04x\n", v, rt);
      }
      ++errors;
    }
  }
  return errors;
}

// =================================================================================================
}  // namespace
}  // namespace clblast

int main() {
  size_t errors = 0;
  std::cout << "* Testing clblast_half.h FloatToHalf and HalfToFloat conversions\n";
  errors += clblast::TestFloatToHalfEdges();
  errors += clblast::TestFloatToHalfNanPreservation();
  errors += clblast::TestHalfToFloatAndRoundTrip();
  std::cout << "    " << (errors == 0 ? 3 : 0) << " test group(s) passed, " << errors << " error(s)\n";
  return (errors == 0) ? 0 : 1;
}

// =================================================================================================
