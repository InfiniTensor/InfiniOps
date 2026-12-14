#include "torch/ops/split/split.h"

#include <utility>

#include "torch/instantiate.h"
#include "torch/storage_overlap.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
Operator<Split, kDev, 1>::Operator(const Tensor input, const int64_t split_size,
                                   const int64_t dim, std::vector<Tensor> outs)
    : Split{input, split_size, dim, std::move(outs)} {}

template <Device::Type kDev>
Operator<Split, kDev, 1>::Operator(const Tensor input,
                                   std::vector<int64_t> split_sizes,
                                   const int64_t dim, std::vector<Tensor> outs)
    : Split{input, std::move(split_sizes), dim, std::move(outs)} {}

template <Device::Type kDev>
void Operator<Split, kDev, 1>::operator()(const Tensor input,
                                          const int64_t split_size,
                                          const int64_t dim,
                                          std::vector<Tensor> outs) const {
  CopyParts(input, outs);
}

template <Device::Type kDev>
void Operator<Split, kDev, 1>::operator()(const Tensor input,
                                          std::vector<int64_t> split_sizes,
                                          const int64_t dim,
                                          std::vector<Tensor> outs) const {
  CopyParts(input, outs);
}

template <Device::Type kDev>
void Operator<Split, kDev, 1>::CopyParts(const Tensor& input,
                                         std::vector<Tensor>& outs) const {
  const bool matching_output_count = outs.size() == out_shapes_.size();
  assert(matching_output_count &&
         "`Split` output count changed after construction.");
  if (!matching_output_count || outs.empty()) return;

  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_input =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, dtype_, device_index_);
  std::vector<at::Tensor> outputs;
  outputs.reserve(outs.size());
  bool overlaps_input = false;
  for (std::size_t i = 0; i < outs.size(); ++i) {
    auto output = ToAtenTensor<kDev>(outs[i].data(), out_shapes_[i],
                                     out_strides_[i], dtype_, device_index_);
    for (const auto& previous : outputs) {
      assert(!StorageSpansOverlap(output, previous) &&
             "Output storage must not overlap.");
    }
    overlaps_input |= StorageSpansOverlap(at_input, output);
    outputs.push_back(std::move(output));
  }
  const auto parts = at::split_with_sizes(
      overlaps_input ? at_input.clone() : at_input, split_sizes_, dim_);
  assert(parts.size() == outputs.size() && "Split part count mismatch.");
  for (std::size_t i = 0; i < parts.size(); ++i) {
    outputs[i].copy_(parts[i]);
  }
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(Split, 1)

}  // namespace infini::ops
