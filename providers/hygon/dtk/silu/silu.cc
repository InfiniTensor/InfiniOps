#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/silu/submission.h"
#include "../common/activation.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Silu;
using Backend = Runtime<Device::Type::kHygon>;

template <Device::Type device, class Storage>
__global__ void silu_inplace(Storage *data, const Tensor::Size *shape,
                             const Tensor::Stride *strides, Tensor::Size elements,
                             Tensor::Size rank, bool contiguous) {
  const Tensor::Size index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    const auto offset = contiguous ? index : IndexToOffset(index, rank, shape, strides);
    data[offset] = silu_detail::Silu<device>(data[offset]);
  }
}

struct SiluLaunch : cuda_style::SiluKernelPolicy {
  template <Device::Type device, class Storage, int size, class Stream>
  static void launch(dim3 grid, dim3 block, Stream stream, Storage *out,
                     const Storage *input, const Tensor::Size *out_shape,
                     const Tensor::Size *input_shape, const Tensor::Stride *out_strides,
                     const Tensor::Stride *input_strides, Tensor::Size elements,
                     Tensor::Size rank, bool out_contiguous, bool input_contiguous) {
    // The contract permits only exact aliases. Use the same value function
    // with a single pointer when live input and output views share storage.
    if (out == input) {
      silu_inplace<device><<<grid, block, 0, stream>>>(
          out, out_shape, out_strides, elements, rank, out_contiguous);
    } else {
      cuda_style::SiluKernelPolicy::launch<device, Storage, size>(
          grid, block, stream, out, input, out_shape, input_shape, out_strides,
          input_strides, elements, rank, out_contiguous, input_contiguous);
    }
  }
};

class SiluPlan final : public sdk::Implementation<Contract> {
public:
  explicit SiluPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::UnarySubmission<Backend, SiluLaunch> submission_;
};

struct hygon_dtk_silu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_silu::publish(sdk::Registry &registry) {
  hygon::add_activation<Contract, Backend>(registry, "pilot.hygon.silu.0", hygon::prepare_silu);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Silu>>
prepare_silu(const contracts::Silu::Args &args) {
  return std::make_unique<SiluPlan>(args);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_silu)
