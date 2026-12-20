#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <variant>

namespace bocp {
  using Attribute                                  = std::variant<std::uint8_t, std::uint32_t, std::uint64_t, double, std::string>;
  using Attributes                                 = std::map<std::string, Attribute>;
  inline constexpr std::uint32_t trajectory_schema = 1;
}    // namespace bocp
