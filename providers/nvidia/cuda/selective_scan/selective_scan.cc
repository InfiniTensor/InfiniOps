#include <infini/ops/contracts/selective_scan.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::SelectiveScan;
constexpr auto device = Device::Type::kNvidia;

std::array<const Tensor *, 10> views(const Contract::Args &a) {
  return {&a.output, &a.x, &a.dt, &a.b, &a.c, &a.a_log, &a.d, &a.gate, &a.dt_bias, &a.state};
}

Support qualify(const Contract::Args &args) {
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
  constexpr auto max = std::numeric_limits<std::size_t>::max();
  const auto batch = args.x.size(0), channels = args.x.size(2);
  if (channels && batch > max / channels)
    return Support::No("SelectiveScan: launch size overflow");
  const auto tensors = views(args);
  for (const auto *tensor : tensors) {
    std::size_t last = 0, product = 1;
    bool empty = false;
    const bool writable = tensor == &args.output || tensor == &args.state;
    for (std::size_t axis = 0; axis < tensor->ndim(); ++axis)
      empty = empty || !tensor->size(axis);
    for (std::size_t dim = tensor->ndim(); dim > 0; --dim) {
      const auto size = tensor->size(dim - 1);
      const auto stride = static_cast<std::size_t>(tensor->stride(dim - 1));
      if (size > 1 && writable && !empty && stride <= last)
        return Support::No("SelectiveScan: overlapping writable layout");
      if (size && stride && size - 1 > (limit - last) / stride)
        return Support::No("SelectiveScan: span overflow");
      if (size) last += (size - 1) * stride;
      if (size && product > max / size)
        return Support::No("SelectiveScan: shape product overflow");
      product *= size;
    }
    if (!empty && last >= limit / tensor->element_size())
      return Support::No("SelectiveScan: byte span overflow");
  }
  return Support::Yes();
}

class ScanPlan final : public sdk::Implementation<Contract> {
public:
  explicit ScanPlan(const Contract::Args &args)
      : layout_{args.x.size(0), args.x.size(1), args.x.size(2), args.b.size(2), {}, true} {
    const auto tensors = views(args);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const auto &tensor = *tensors[i];
      std::size_t expected = 1;
      for (std::size_t dim = tensor.ndim(); dim > 0; --dim) {
        const auto axis = dim - 1;
        layout_.strides[i][axis] = tensor.stride(axis);
        if (tensor.size(axis) > 1 && tensor.stride(axis) != static_cast<std::ptrdiff_t>(expected))
          layout_.contiguous = false;
        expected *= tensor.size(axis);
      }
    }
  }

  // Retain host replay for the fixed stateful implementation.
  void execute(const Context &context, const Contract::Args &a, const Contract::Attrs &) override {
    nvidia_selective_scan::submit(static_cast<cudaStream_t>(context.stream), a.x.dtype(), a.a_log.dtype(), layout_,
        {a.output.data(), a.x.data(), a.dt.data(), a.b.data(), a.c.data(), a.a_log.data(),
         a.d.data(), a.gate.data(), a.dt_bias.data(), a.state.data()});
  }

private:
  nvidia_selective_scan::ScanLayout layout_;
};

struct nvidia_cuda_selective_scan final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_selective_scan::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.selective_scan";
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return qualify(args);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<ScanPlan>(args);
      },
      device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_selective_scan)
