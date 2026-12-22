#ifndef INFINI_OPS_MOORE_COPY_KERNEL_H_
#define INFINI_OPS_MOORE_COPY_KERNEL_H_

#include "kernel.cuh"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/copy/kernel.h"

namespace infini::ops {

template <>
class Operator<Copy, Device::Type::kMoore>
    : public CudaCopy<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }
  Operator(const Tensor input, const bool non_blocking, Tensor out)
      : CudaCopy(input, non_blocking, out) {
    size_t dimension = ndim_, inner = 1;
    while (dimension) {
      const auto d = dimension - 1;
      if (out_shape_[d] != 1 &&
          (input_strides_[d] != static_cast<ptrdiff_t>(inner) ||
           out_strides_[d] != static_cast<ptrdiff_t>(inner)))
        break;
      inner *= out_shape_[d];
      --dimension;
    }
    const auto bytes = static_cast<ptrdiff_t>(kDataTypeToSize.at(input_type_));
    // Narrow or odd-width slices can have contiguous elements without
    // 16-byte row alignment. A 3D grid avoids per-element stride division.
    if (bytes == 2 && dimension <= 2 && inner >= 32 &&
        inner <= size_t{0x7fffffff} * 256 && inner % 8) {
      for (size_t d = 0; d < dimension; ++d) {
        if (out_shape_[d] > 65535) return;
        rows_[d] = out_shape_[d];
        input_strides_pack_[d] = input_strides_[d];
        out_strides_pack_[d] = out_strides_[d];
      }
      scalar_columns_ = inner;
      return;
    }
    if (dimension > 3 || inner * bytes % 16) return;
    columns_ = inner * bytes / 16;
    for (size_t d = 0; d < dimension; ++d) {
      if (input_strides_[d] * bytes % 16 || out_strides_[d] * bytes % 16 ||
          out_shape_[d] > 65535) {
        columns_ = 0;
        return;
      }
      rows_[d] = out_shape_[d];
      input_strides_pack_[d] = input_strides_[d] * bytes / 16;
      out_strides_pack_[d] = out_strides_[d] * bytes / 16;
    }
  }
  void operator()(const Tensor input, const bool non_blocking,
                  Tensor out) const override {
    if (!output_size_ || SameView(input, out)) return;
    if (scalar_columns_ && !(reinterpret_cast<uintptr_t>(input.data()) & 1) &&
        !(reinterpret_cast<uintptr_t>(out.data()) & 1)) {
      const dim3 grid(utils::CeilDiv(scalar_columns_, size_t{256}), rows_[0],
                      rows_[1]);
      moore_copy_detail::
          Rows16<<<grid, 256, 0, static_cast<musaStream_t>(stream_)>>>(
              static_cast<const unsigned short*>(input.data()),
              static_cast<unsigned short*>(out.data()), scalar_columns_,
              input_strides_pack_[0], input_strides_pack_[1],
              out_strides_pack_[0], out_strides_pack_[1]);
      return;
    }
    if (!columns_ || (reinterpret_cast<uintptr_t>(input.data()) & 15) ||
        (reinterpret_cast<uintptr_t>(out.data()) & 15)) {
      CudaCopy<Runtime<Device::Type::kMoore>>::operator()(input, non_blocking,
                                                          out);
      return;
    }
    const auto threads_per_row = rows_[2] == 1 ? 256 : std::min<size_t>(256, columns_);
    const dim3 block(threads_per_row, 256 / threads_per_row);
    const auto column_blocks = utils::CeilDiv(columns_, static_cast<size_t>(block.x));
    const auto row_blocks = utils::CeilDiv(rows_[2], static_cast<size_t>(block.y));
    const dim3 grid(column_blocks * row_blocks, rows_[0], rows_[1]);
    moore_copy_detail::Rows<<<grid, block, 0, static_cast<musaStream_t>(stream_)>>>(
        static_cast<const uint4*>(input.data()),
        static_cast<uint4*>(out.data()), columns_, input_strides_pack_[0],
        input_strides_pack_[1], out_strides_pack_[0], out_strides_pack_[1],
        rows_[2], column_blocks, input_strides_pack_[2], out_strides_pack_[2]);
  }

 private:
  size_t scalar_columns_{0};
  size_t columns_{0}, rows_[3]{1, 1, 1};
  ptrdiff_t input_strides_pack_[3]{}, out_strides_pack_[3]{};
};

}  // namespace infini::ops

#endif
