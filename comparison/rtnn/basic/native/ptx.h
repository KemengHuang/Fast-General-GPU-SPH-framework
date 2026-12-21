#pragma once
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include "metrics.h"

template<class T>
constexpr T roundUp(T value, T alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

namespace sutil {
inline std::string getPtxString(const char *name)
{
    std::ifstream file(std::string(RTNN_PTX_DIR) + name + ".ptx", std::ios::binary);
    if (!file) throw std::runtime_error("Missing RTNN PTX");
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}
} // namespace sutil
