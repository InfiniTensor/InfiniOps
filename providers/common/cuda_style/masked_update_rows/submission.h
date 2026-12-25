// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/masked_update_rows.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {

namespace masked_update_rows_detail {

constexpr unsigned int kThreads = 128;
constexpr int kVectorBytes = 16;

// Whether a thread can take 16 bytes of a row: the element is 16 or 32
// bits wide, the row's width is a whole number of vectors, and every tensor
// starts on a 16-byte boundary.
inline bool VectorRows(const Tensor& fresh, const Tensor& cache,
                       const Tensor& out) {
  const auto element = fresh.element_size();
  if (element != 2 && element != 4) return false;
  if (fresh.size(1) % (kVectorBytes / element) != 0) return false;
  for (const Tensor* tensor : {&fresh, &cache, &out}) {
    if (reinterpret_cast<std::uintptr_t>(tensor->data()) % kVectorBytes != 0)
      return false;
  }
  return true;
}

}  // namespace masked_update_rows_detail


template <typename Backend>
struct MaskedUpdateRowsSubmission {
  using Contract = contracts::MaskedUpdateRows;
  explicit MaskedUpdateRowsSubmission(const Context &) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &) {
    if (a.fresh.size(0) > INT_MAX || a.fresh.size(1) > 65535 * masked_update_rows_detail::kThreads)
      return Support::No("MaskedUpdateRows: unsupported kernel geometry");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &) const {
    const auto &fresh = a.fresh;
    const auto &live = a.mask;
    const auto &cache = a.cache;
    const auto &out = a.out;
    const auto rows = fresh.size(0);
    const auto width = fresh.size(1);
    if (rows == 0 || width == 0) return;
    namespace detail = masked_update_rows_detail;
    const int per_thread =
        detail::VectorRows(fresh, cache, out)
            ? static_cast<int>(detail::kVectorBytes / fresh.element_size())
            : 1;
    const auto columns = width / per_thread;
    // Rows on the x axis: it takes 2^31 blocks where y would stop at 65535.
    const dim3 grid(
        static_cast<unsigned>(rows),
        static_cast<unsigned>(utils::CeilDiv(columns, detail::kThreads)));

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>>(
        {static_cast<int64_t>(fresh.dtype())},
        [&](auto list_tag) {
          using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          const Data* fresh_data = reinterpret_cast<const Data*>(fresh.data());
          const int8_t* live_data =
              reinterpret_cast<const int8_t*>(live.data());
          Data* cache_data = reinterpret_cast<Data*>(const_cast<void *>(cache.data()));
          Data* out_data = reinterpret_cast<Data*>(const_cast<void *>(out.data()));
          if (per_thread == 1) {
            MaskedUpdateRowsKernel<Backend::kDeviceType, Data>
                <<<grid, detail::kThreads, 0, cuda_stream>>>(
                    fresh_data, live_data, cache_data, out_data, width);
          } else {
            MaskedUpdateRowsVectorKernel<Backend::kDeviceType, Data>
                <<<grid, detail::kThreads, 0, cuda_stream>>>(
                    fresh_data, live_data, cache_data, out_data, columns);
          }
        },
        "CudaMaskedUpdateRows::operator()");
  }
};
} // namespace infini::ops::cuda_style
