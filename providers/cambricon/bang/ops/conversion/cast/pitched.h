#pragma once
#include "../../numeric.h"

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// MTP592 is little-endian. Insert each BF16 word above a zero halfword.
// A floating-point conversion here would canonicalize NaN payloads, unlike
// unpack_bf16 in the general strided kernel.
template <bool Repeated>
__mlu_global__ void expand_rows(const unsigned short *src, unsigned short *dst,
                               int rows, int width, int input_pitch, int pitch, int repeats) {
  if (__is_mpu()) return;
  constexpr int tile = 1024;
  __nram__ unsigned short input[tile], output[2 * tile];
  const int tiles = (width + tile - 1) / tile;
  __bang_write_value(output, 2 * tile, std::uint16_t{0});
  for (int block = taskId; block < rows * tiles; block += taskDim) {
    const int row = block / tiles;
    const int col = (block % tiles) * tile;
    const int n = width - col < tile ? width - col : tile;
    const int source_row = Repeated ? row / repeats : row;
    __memcpy(input, src + source_row * input_pitch + col, 2 * n, GDRAM2NRAM);
    __memcpy(output + 1, input, 2, NRAM2NRAM, 4, 2, n - 1);
    __memcpy(dst + 2 * (row * pitch + col), output, 4 * n, NRAM2GDRAM);
  }
}
} // namespace
#else
#include <infini/ops/contracts/cast.h>
namespace {
// Called inside the existing Numeric domain. Its count and span checks
// bound rows * tiles and the last destination halfword to signed int.
bool pitched_widen(const Context &ctx, const contracts::Cast::Args &a) {
  const auto &y = a.out;
  if (a.input.dtype() != DataType::kBFloat16 || y.dtype() != DataType::kFloat32 ||
      y.ndim() != 2 || y.size(0) < 2 || y.size(1) < 64 || y.stride(1) != 1 ||
      std::size_t(y.stride(0)) <= y.size(1) || !a.input.IsContiguous() ||
      reinterpret_cast<std::uintptr_t>(a.input.data()) % 2 ||
      reinterpret_cast<std::uintptr_t>(y.data()) % 4)
    return false;
  int isa = 0;
  unsigned long long id = 0;
  return ctx.device.type() == Device::Type::kCambricon &&
         cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, ctx.device.index()) == cnrtSuccess &&
         isa == 592 && cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &id) == cnrtSuccess;
}
} // namespace
#endif
