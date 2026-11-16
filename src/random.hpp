#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace bocp::detail {

  // Philox4x32-10, independently expressed from Salmon et al., SC11:
  // https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
  // A bijection on a 128-bit counter, keyed by the 64-bit simulation seed.
  inline std::array<std::uint32_t, 4> philox(std::array<std::uint32_t, 4> counter, const std::uint64_t seed) noexcept(true) {
    auto key0 = static_cast<std::uint32_t>(seed);
    auto key1 = static_cast<std::uint32_t>(seed >> 32);
    for (int round = 0; round < 10; ++round) {
      const std::uint64_t product0  = UINT64_C(0xd2511f53) * counter[0];
      const std::uint64_t product1  = UINT64_C(0xcd9e8d57) * counter[2];
      counter                       = {static_cast<std::uint32_t>(product1 >> 32) ^ counter[1] ^ key0, static_cast<std::uint32_t>(product1),
                                       static_cast<std::uint32_t>(product0 >> 32) ^ counter[3] ^ key1, static_cast<std::uint32_t>(product0)};
      key0                         += UINT32_C(0x9e3779b9);
      key1                         += UINT32_C(0xbb67ae85);
    }
    return counter;
  }

  inline std::array<double, 4> uniforms(const std::uint64_t seed, const std::uint64_t particle, const std::uint64_t stream) noexcept(true) {
    std::array<double, 4> values{};
    // Separate counter fields prevent overlap between particles and OU updates.
    // Allowed particle counts keep 2*particle+1 well below the uint64 limit.
    for (std::uint64_t block = 0; block < 2; ++block) {
      const auto index = 2 * particle + block;
      const auto words = philox({static_cast<std::uint32_t>(index), static_cast<std::uint32_t>(index >> 32), static_cast<std::uint32_t>(stream),
                                 static_cast<std::uint32_t>(stream >> 32)},
                                seed);
      for (std::size_t pair = 0; pair < 2; ++pair) {
        const auto bits = (static_cast<std::uint64_t>(words[2 * pair]) << 32) | words[2 * pair + 1];
        // Exactly representable midpoints, strictly between zero and one.
        values[2 * block + pair] = (static_cast<double>(bits >> 12) + 0.5) * 0x1p-52;
      }
    }
    return values;
  }

}    // namespace bocp::detail
