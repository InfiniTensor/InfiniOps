#pragma once

#include <bang.h>
#include <cstdint>

namespace {
// Before copying 1..4096 valid BF16 words, clear only the last incomplete
// vector. BANG selects the store width from the value, not the void* dst.
__mlu_func__ unsigned prepare_cast_tail(unsigned short *packed, unsigned n) {
  constexpr unsigned lanes = 64;
  const unsigned padded = (n + lanes - 1) / lanes * lanes;
  if (n != padded)
    __bang_write_value(packed + (padded - lanes), lanes, std::uint16_t{0});
  return padded;
}
} // namespace
