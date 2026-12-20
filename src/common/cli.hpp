#pragma once

#include "build_options.hpp"
#include <algorithm>
#include <charconv>
#include <concepts>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace bocp {
  template <typename T>
  T number(const std::string_view text, const std::string& option) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
      throw std::invalid_argument("Invalid value for " + option + ": " + std::string(text));
    }
    if constexpr (std::floating_point<T>) {
      if (!finite_binary64(value)) { throw std::invalid_argument("Nonfinite value for " + option); }
    }
    return value;
  }

  // BP datasets are directories. An output inside another output (or the input)
  // aliases it just as surely as a symlink or two spellings of the same file.
  inline void require_distinct_paths(const std::filesystem::path& first, const std::filesystem::path& second) {
    namespace fs = std::filesystem;
    const auto a = fs::weakly_canonical(fs::absolute(first)), b = fs::weakly_canonical(fs::absolute(second));
    const auto within = [](const fs::path& child, const fs::path& parent) {
      const auto relative = child.lexically_relative(parent);
      return !relative.empty() && *relative.begin() != "..";
    };
    // A filename outside a BP5 directory can still be a hard link to its
    // metadata or data. Check the dataset's files before opening any output.
    const auto aliases_member = [](const fs::path& directory, const fs::path& file) {
      if (!fs::is_directory(directory) || !fs::is_regular_file(file)) { return false; }
      return std::ranges::any_of(fs::directory_iterator(directory), [&](const auto& member) {
        return member.is_regular_file() && fs::equivalent(member.path(), file);
      });
    };
    if (within(a, b) || within(b, a) || (fs::exists(a) && fs::exists(b) && fs::equivalent(a, b)) || aliases_member(a, b) || aliases_member(b, a)) {
      throw std::invalid_argument("Paths must be different files and may not overlap: " + first.string() + " and " + second.string());
    }
  }
}    // namespace bocp
