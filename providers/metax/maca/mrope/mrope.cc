#include "submission.h"

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/ops/mrope/kernel.cuh"

namespace infini::ops::metax::mrope {
template <class T, class P>
void launch(const Contract::Args &args, const Contract::Attrs &attrs, mcStream_t stream) {
  const bool axes = args.p.ndim() == 2;
  const auto head = attrs.head_size;
  MropeKernel<device, T, P><<<static_cast<unsigned>(args.q.size(0)), 256, 0, stream>>>(
      static_cast<T *>(const_cast<void *>(args.qo.data())),
      static_cast<T *>(const_cast<void *>(args.ko.data())),
      static_cast<const T *>(args.q.data()), static_cast<const T *>(args.k.data()),
      static_cast<const T *>(args.cos.data()), static_cast<const T *>(args.sin.data()),
      static_cast<const P *>(args.p.data()), args.q.size(1) / head, args.k.size(1) / head,
      head, attrs.rotary_dim, args.qo.stride(0), args.ko.stride(0), args.q.stride(0),
      args.k.stride(0), args.cos.stride(0), args.sin.stride(0), axes ? args.p.stride(0) : 0,
      args.p.stride(-1), args.cos.size(0), attrs.sections_t, attrs.sections_h, attrs.sections_w,
      axes, attrs.interleaved);
}

template <class T>
void launch_position_type(const Contract::Args &args, const Contract::Attrs &attrs, mcStream_t stream) {
  if (args.p.dtype() == DataType::kInt32)
    launch<T, std::int32_t>(args, attrs, stream);
  else
    launch<T, std::int64_t>(args, attrs, stream);
}

void submit(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto stream = static_cast<mcStream_t>(context.stream);
  switch (args.q.dtype()) {
  case DataType::kFloat16: launch_position_type<__half>(args, attrs, stream); break;
  case DataType::kBFloat16: launch_position_type<__maca_bfloat16>(args, attrs, stream); break;
  case DataType::kFloat32: launch_position_type<float>(args, attrs, stream); break;
  case DataType::kFloat64: launch_position_type<double>(args, attrs, stream); break;
  default: throw std::logic_error("invalid prepared MRoPE dtype");
  }
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess)
    throw std::runtime_error(mcGetErrorString(status));
}
} // namespace infini::ops::metax::mrope

namespace {
using namespace infini::ops;
namespace native = metax::mrope;
using Contract = native::Contract;

class MropePlan final : public sdk::Implementation<Contract> {
public:
  MropePlan(const Context &context, const Contract::Args &args) {
    if (args.q.size(0)) {
      const auto support = native::owning_context(context, owner_);
      if (!support)
        throw std::invalid_argument(support.reason);
    }
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.q.size(0))
      return;
    mcCtx_t current{};
    const auto support = native::owning_context(context, current);
    if (!support)
      throw std::invalid_argument(support.reason);
    if (current != owner_)
      throw std::invalid_argument("MRoPE requires its preparing MACA context");
    native::submit(context, args, attrs);
  }

private:
  mcCtx_t owner_{};
};

struct metax_maca_mrope final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_mrope::publish(sdk::Registry &registry) {
  const auto id = std::string(native::provider_family) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        auto support = native::supported_layout(args);
        if (!support || !args.q.size(0))
          return support;
        mcCtx_t current{};
        return native::owning_context(context, current);
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<MropePlan>(context, args);
      },
      native::device});
#ifdef INFINIOPS_METAX_MROPE_LEGACY_DEFAULT
  registry.set_default<Contract>(native::device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mrope)
