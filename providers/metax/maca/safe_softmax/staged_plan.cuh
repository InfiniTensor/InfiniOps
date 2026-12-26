#pragma once

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/metax/runtime_utils.h"
#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/ops/softmax_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"
#include "staged.cuh"
#include <algorithm>

namespace infini::ops::metax::safe_rows {
using Safe = contracts::SafeSoftmax;
using Backend = metax_training::Backend;

template<unsigned Block>
__global__ void forward(const float *input, float *out) {
  __shared__ volatile float numerator[columns];
  __shared__ float peak, total;
  const unsigned offset = (blockIdx.y * gridDim.x + blockIdx.x) * columns;
  const unsigned lane = threadIdx.x;
  Stripe<Block> stripe;
  bool any;
  const float maximum = BlockMax<Block>(stripe.load(input + offset, lane, any));
  if (!lane) peak = maximum;
  // This block-wide vote doubles as the barrier that publishes the maximum.
  const bool visible = __syncthreads_or(any);
  if (visible) {
    const float sum = BlockSum<Block>(stripe.stage(numerator, lane, peak));
    if (!lane) total = sum;
    __syncthreads();
  }
  stripe.store(out + offset, numerator, lane, visible ? total : 1.f, visible);
}

class StagedPlan final : public sdk::Implementation<Safe> {
  const ContextIdentity owner_ = current_context();
  // Keep the original lane assignment, including on devices with lower limits.
  const int block_ = std::min(RuntimeUtils<Backend::device>::GetOptimalBlockSize(), 1024);

  template<unsigned Block>
  static void submit(const Safe::Args &a, mcStream_t stream) {
    const dim3 grid(static_cast<unsigned>(a.input.size(0)) / 2, 2);
    forward<Block><<<grid, Block, 0, stream>>>(static_cast<const float *>(a.input.data()),
        static_cast<float *>(const_cast<void *>(a.out.data())));
  }

public:
  Support binding_support(const Context &ctx) const override {
    if (!ctx.stream || !Backend::current(ctx) || !owner_.context || !(owner_ == current_context()))
      return Support::No("MetaX staged SafeSoftmax requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Safe::Args &a, const Safe::Attrs &) override {
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    Backend::check_launch();
    switch (block_) {
    case 128: submit<128>(a, stream); break;
    case 256: submit<256>(a, stream); break;
    case 512: submit<512>(a, stream); break;
    case 1024: submit<1024>(a, stream); break;
    default: throw std::invalid_argument("Unsupported MACA Softmax block size");
    }
    Backend::check_launch();
  }
};
} // namespace infini::ops::metax::safe_rows
