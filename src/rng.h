// Panorama stitcher, CSC14120 Parallel Programming final project.
// Seeded pseudo-random generator shared by the app and the tools.
//
// Authors: Bui Huy Giap
// Sources and references:
//   - G. Marsaglia. Random number generators. JMASM 2003. (multiply-with-carry)
//   - S. Vigna, MWC generators, https://prng.di.unimi.it (lag-3 multiply-with-carry layout)

#pragma once

#include <cstdint>

// Seeded pseudo-random generator (lag-3 multiply-with-carry), shared by the
// app and tools/gen_brief_pattern.cpp. Pure integer arithmetic, so the same
// seed yields the same sequence on every platform and in every version.
struct Generator {
  static auto from_seed(const uint64_t seed[4]) -> Generator {
    auto generator = Generator{};
    auto carry = seed[3];
    for (auto i = uint32_t{0}; i < 3; ++i) {
      const auto m = (__uint128_t)seed[i] * kMul + carry;
      generator.state[i] = m;
      carry = m >> 64;
    }
    generator.state[3] = carry ? carry : 1;
    generator.next();
    return generator;
  }

  auto next() -> uint64_t {
    const auto result = state[2] ^ state[3];
    const auto m = (__uint128_t)state[0] * kMul + state[3];
    state[0] = state[1];
    state[1] = state[2];
    state[2] = m;
    state[3] = m >> 64;
    return result;
  }

 private:
  explicit Generator() = default;

  uint64_t state[4];
  static constexpr auto kMul = uint64_t{0xfff50ea19bd7a2c5};
};
