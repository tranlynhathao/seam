// Panorama stitcher, CSC14120 Parallel Programming final project.
// println helper (stand-in for C++23 std::println).
//
// Authors: Bui Huy Giap
// Sources and references:
//   - None beyond the C++ standard library.

#pragma once

#include <cstdio>
#include <format>
#include <string>
#include <utility>

// Stand-in for C++23 std::println, whose <print> header needs GCC 14+
// (newer than Colab's default compiler).
template <class... Args>
inline auto println(std::FILE* out, std::format_string<Args...> fmt, Args&&... args) -> void {
  auto line = std::format(fmt, std::forward<Args>(args)...);
  line += '\n';
  std::fputs(line.c_str(), out);
}
