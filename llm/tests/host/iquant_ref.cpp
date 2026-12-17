// extern "C" bridge to the q4o C++ reference dequantizer, for iquant_verify.c.
// Compiled against the untouched q4o sources (src/quant.cpp + src/gguf.cpp).
#include <cstdint>

#include "q4o/quant.hpp"

extern "C" int q4o_dequantize_ref(uint32_t type, const void* src, float* dst,
                                  uint64_t n) {
  q4o::dequantize(static_cast<q4o::GGMLType>(type), src, dst, n);
  return 0;
}