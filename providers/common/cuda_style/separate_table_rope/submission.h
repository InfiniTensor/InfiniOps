// Ported from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d, MIT.
#pragma once

#include <infini/ops/runtime.h>
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rotary_embedding_infinilm/kernel.cuh"
#include "native/cuda/ops/separate_table_rope/layout.h"
#include "native/cuda/runtime_utils.h"

#include <stdexcept>

namespace infini::ops::cuda_style {

template <bool IsNeox, typename Backend, typename T, typename TAngle>
void LaunchRopeKernel(dim3 grid, int block_size,
                      typename Backend::Stream cuda_stream, T* out_ptr,
                      const T* input_ptr, const void* pos_ids_ptr,
                      DataType pos_dtype, const TAngle* sin_ptr,
                      const TAngle* cos_ptr, size_t table_dim,
                      ptrdiff_t out_stride_batch, ptrdiff_t out_stride_seqlen,
                      ptrdiff_t out_stride_nhead, ptrdiff_t input_stride_batch,
                      ptrdiff_t input_stride_seqlen,
                      ptrdiff_t input_stride_nhead, ptrdiff_t pos_stride_batch,
                      bool pos_has_batch_dim, bool has_batch_dim) {
  if (pos_dtype == DataType::kInt64) {
    RopeKernel<IsNeox, Backend::kDeviceType, T, int64_t, TAngle>
        <<<grid, block_size, 0, cuda_stream>>>(
            out_ptr, input_ptr, reinterpret_cast<const int64_t*>(pos_ids_ptr),
            sin_ptr, cos_ptr, table_dim, out_stride_batch, out_stride_seqlen,
            out_stride_nhead, input_stride_batch, input_stride_seqlen,
            input_stride_nhead, pos_stride_batch, pos_has_batch_dim,
            has_batch_dim);
  } else {
    RopeKernel<IsNeox, Backend::kDeviceType, T, int32_t, TAngle>
        <<<grid, block_size, 0, cuda_stream>>>(
            out_ptr, input_ptr, reinterpret_cast<const int32_t*>(pos_ids_ptr),
            sin_ptr, cos_ptr, table_dim, out_stride_batch, out_stride_seqlen,
            out_stride_nhead, input_stride_batch, input_stride_seqlen,
            input_stride_nhead, pos_stride_batch, pos_has_batch_dim,
            has_batch_dim);
  }
}

template <class Backend>
class SeparateTableRopeSubmission {
public:
  void run(typename Backend::Stream stream, const Tensor &x, const Tensor &p,
           const Tensor &s, const Tensor &c, bool neox, const Tensor &y) const {
    // Positions must be in [0, s.size(0)).
    if (!separate_rope_nvidia::layout_supported(x, p, s, c, neox, y))
      throw std::invalid_argument(
          "SeparateTableRope: NVIDIA unsupported rebind");
    if (x.numel() == 0) return;
    const auto rank = x.ndim();
    const bool batched = rank == 4;
    const bool batch_pos = p.ndim() == 2;
    const auto batch = batched ? x.size(0) : 1;
    dim3 grid(static_cast<unsigned>(x.size(rank - 3)),
              static_cast<unsigned>(x.size(rank - 2)),
              static_cast<unsigned>(batch));
    using DataTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
    using AngleTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
    DispatchFunc<DataTypes, AngleTypes, SupportedCudaBlockSizesType<1024>>(
        {static_cast<int64_t>(x.dtype()), static_cast<int64_t>(s.dtype()),
         block_size_},
        [&](auto tag) {
          using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
          using Angle = TypeMapType<Backend::kDeviceType, ListGet<1>(tag)>;
          constexpr int kBlock = ListGet<2>(tag);
          // Existing kernel true = interleaved pair (GPT-J), false = split
          // half (GPT-NeoX). Preserve the public bool neox convention, not the
          // old wrapper name.
          auto launch = [&](auto interleaved) {
            LaunchRopeKernel<decltype(interleaved)::value, Backend, Data,
                             Angle>(
                grid, kBlock, stream, static_cast<Data*>(const_cast<void *>(y.data())),
                reinterpret_cast<const Data*>(x.data()), p.data(), p.dtype(),
                reinterpret_cast<const Angle*>(s.data()),
                reinterpret_cast<const Angle*>(c.data()), s.size(1),
                batched ? y.stride(0) : 0, y.stride(rank - 3),
                y.stride(rank - 2), batched ? x.stride(0) : 0,
                x.stride(rank - 3), x.stride(rank - 2),
                batch_pos ? p.stride(0) : 0, batch_pos, batched);
          };
          if (neox)
            launch(std::false_type{});
          else
            launch(std::true_type{});
        },
        "SeparateTableRope NVIDIA");
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }

private:
  static int prepare_block_size() {
    const int block = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    if (block != 128 && block != 256 && block != 512 && block != 1024)
      throw std::runtime_error(
          "SeparateTableRope: unsupported NVIDIA block size");
    return block;
  }
  const int block_size_ = prepare_block_size();
};

} // namespace infini::ops::cuda_style
