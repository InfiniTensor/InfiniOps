#include <infini/ops/contracts/argmax.h>
#include <infini/rt/hygon/data_type_.h>
#include <infini/rt/hygon/runtime_.h>

#include "dispatcher.h"
// The fixed source path names NVIDIA, but this device code uses CUDA-style
// block operations and is compiled here against the DTK headers and runtime.
#include "native/cuda/nvidia/ops/argmax/kernel.cuh"
#include "../common/device_qualification.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using namespace infini::ops;
namespace reduction = nvidia_argmax_detail;
constexpr auto device = Device::Type::kHygon;
using Backend = infini::rt::runtime::Runtime<device>;
constexpr char modern_id[] = "pilot.hygon.argmax.nan.0";
using Contract = contracts::Argmax;

class ArgmaxKernel final : public sdk::Implementation<Contract> {
public:
  ArgmaxKernel(unsigned rows, int width)
      : rows_(rows), width_(width), chunks_(1 + (width - 1) / reduction::kChunkWidth) {}

  std::size_t workspace_size_in_bytes() const override {
    return chunks_ > 1 ? static_cast<std::size_t>(rows_) * chunks_ *
                             sizeof(reduction::Candidate)
                       : 0;
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (workspace_size_in_bytes())
      check_workspace(context, args);
    // The contract keeps view metadata const while the output storage is writable.
    auto *out = const_cast<std::int64_t *>(
        static_cast<const std::int64_t *>(args.out.data()));
    DispatchFunc<device, ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>>(
        args.input.dtype(), [&](auto tag) {
          using T = typename decltype(tag)::type;
          launch(static_cast<const T *>(args.input.data()), out,
                 static_cast<cudaStream_t>(context.stream), context.workspace);
        }, "Hygon Argmax");
  }

private:
  void check_workspace(const Context &context, const Contract::Args &args) const {
    const auto begin = reinterpret_cast<std::uintptr_t>(context.workspace);
    const auto bytes = workspace_size_in_bytes();
    if (begin % alignof(reduction::Candidate) ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes)
      throw std::invalid_argument("invalid Hygon Argmax workspace");
    for (const auto *tensor : {&args.input, &args.out}) {
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data());
      const auto span = tensor->numel() * tensor->element_size();
      if (address < begin + bytes && begin < address + span)
        throw std::invalid_argument("Hygon Argmax workspace overlaps a tensor");
    }
  }

  static void check_launch() {
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }

  template <class T>
  void launch(const T *input, std::int64_t *out, cudaStream_t stream,
              void *workspace) const {
    if (chunks_ == 1) {
      reduction::RowsKernel<T><<<rows_, reduction::kThreads, 0, stream>>>(
          input, out, width_);
    } else {
      auto *partials = static_cast<reduction::Candidate *>(workspace);
      const auto grid = static_cast<unsigned>(std::min<std::size_t>(
          static_cast<std::size_t>(rows_) * chunks_, 65535));
      reduction::PartialsKernel<T><<<grid, reduction::kThreads, 0, stream>>>(
          input, partials, rows_, width_, chunks_);
      check_launch();
      reduction::FinishKernel<<<rows_, reduction::kThreads, 0, stream>>>(
          partials, out, rows_, chunks_);
    }
    check_launch();
  }

  unsigned rows_;
  int width_;
  int chunks_;
};

Support supports_argmax(const Context &context, const Contract::Args &args,
                        const Contract::Attrs &attrs) {
  if (context.device.type() != device)
    return Support::No("wrong Hygon Argmax device");
  const auto &input = args.input;
  if (input.dtype() != DataType::kFloat16 && input.dtype() != DataType::kBFloat16 &&
      input.dtype() != DataType::kFloat32)
    return Support::No("Hygon native Argmax requires FP16, BF16 or FP32 input");
  if (!input.IsContiguous() || !args.out.IsContiguous() ||
      (attrs.dim && (input.ndim() != 2 || (*attrs.dim != 1 && *attrs.dim != -1))))
    return Support::No("Hygon Argmax requires a contiguous flat or last-axis matrix reduction");
  const auto rows = attrs.dim ? input.size(0) : 1;
  const auto width = attrs.dim ? input.size(1) : input.numel();
  if (!rows || rows > 65535 || !width || width > std::numeric_limits<int>::max())
    return Support::No("Hygon Argmax exceeds the launch domain");
  // The strict Plan rechecks this predicate before dispatching the kernel.
  return hygon::qualify_current_device<Backend>(context, "Argmax");
}

struct hygon_dtk_argmax final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_argmax::publish(sdk::Registry &registry) {
  sdk::Provider<Contract> provider;
  provider.id = modern_id;
  provider.device = device;
  provider.contract_hash = Contract::hash;
  provider.supports = supports_argmax;
  provider.prepare = [](const Context &, const Contract::Args &args,
                        const Contract::Attrs &attrs) {
    const auto rows = attrs.dim ? args.input.size(0) : 1;
    const auto width = attrs.dim ? args.input.size(1) : args.input.numel();
    return std::make_unique<ArgmaxKernel>(static_cast<unsigned>(rows),
                                          static_cast<int>(width));
  };
  registry.add(std::move(provider));
  registry.set_default<Contract>(device, modern_id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_argmax)
