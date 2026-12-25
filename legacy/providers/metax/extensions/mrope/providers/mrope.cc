#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <infini/ops/compat/generated.h>
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/ops/mrope/kernel.cuh"

#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::Mrope;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.mrope.0";

Support qualify(const Context &context, const Contract::Args &args,
                const Contract::Attrs &attrs, bool storage) {
  if (context.device.type() != device)
    return Support::No("MRoPE requires a MetaX device");
  const auto valid = Contract::validate(context, args, attrs, storage);
  if (!valid)
    return valid;
  if (args.q.size(0) > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("MRoPE token count exceeds the MACA grid limit");
  for (const auto *tensor : {&args.q, &args.k, &args.qo, &args.ko})
    if (tensor->stride(1) != 1)
      return Support::No("MRoPE requires contiguous head coordinates");
  for (const auto *table : {&args.cos, &args.sin})
    if (table->stride(1) != 1)
      return Support::No("MRoPE requires contiguous angle columns");
  return Support::Yes();
}

Support owning_context(const Context &context, mcCtx_t &current) {
  int ordinal = -1;
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() ||
      mcCtxGetCurrent(&current) != mcSuccess || !current)
    return Support::No("MRoPE requires its active MACA device context");
  if (context.stream) {
    mcCtx_t stream_owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &stream_owner) != mcSuccess ||
        stream_owner != current)
      return Support::No("MRoPE requires a stream owned by its active MACA context");
  }
  return Support::Yes();
}

Tensor checked_query(const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto supported = qualify(Context(args.q.device()), args, attrs, true);
  if (!supported)
    throw std::invalid_argument(supported.reason);
  return args.q;
}

class NativeMrope final : public Mrope {
public:
  NativeMrope(Tensor q, Tensor k, Tensor cos, Tensor sin, Tensor p, int head,
              int rot, int st, int sh, int sw, bool interleaved, Tensor qo, Tensor ko)
      : Mrope(checked_query({q, k, cos, sin, p, qo, ko}, {head, rot, st, sh, sw, interleaved}),
              k, cos, sin, p, head, rot, st, sh, sw, interleaved, qo, ko),
        prepared_(Contract::metadata({q, k, cos, sin, p, qo, ko})),
        attrs_{head, rot, st, sh, sw, interleaved} {
    if (q.size(0)) {
      const auto supported = owning_context(Context(q.device()), owner_);
      if (!supported)
        throw std::invalid_argument(supported.reason);
    }
  }

  static bool supports(const Tensor &q, const Tensor &k, const Tensor &cos,
                       const Tensor &sin, const Tensor &p, int head, int rot,
                       int st, int sh, int sw, bool interleaved, const Tensor &qo,
                       const Tensor &ko) {
    return static_cast<bool>(qualify(Context(q.device()), {q, k, cos, sin, p, qo, ko},
                                     {head, rot, st, sh, sw, interleaved}, false));
  }

  bool capture_safe() const override { return false; }

  void operator()(Tensor q, Tensor k, Tensor cos, Tensor sin, Tensor p, int head,
                  int rot, int st, int sh, int sw, bool interleaved,
                  Tensor qo, Tensor ko) const override {
    Contract::Args args{q, k, cos, sin, p, qo, ko};
    const Contract::Attrs attrs{head, rot, st, sh, sw, interleaved};
    Context context(q.device());
    context.stream = stream_;
    const auto supported = qualify(context, args, attrs, true);
    if (!supported)
      throw std::invalid_argument(supported.reason);
    if (!(attrs == attrs_) || !Contract::matches_metadata(args, prepared_))
      throw std::invalid_argument("MRoPE metadata changed after preparation");
    if (!q.size(0))
      return;
    mcCtx_t current{};
    const auto native = owning_context(context, current);
    if (!native)
      throw std::invalid_argument(native.reason);
    if (current != owner_)
      throw std::invalid_argument("MRoPE requires its preparing MACA context");

    switch (q.dtype()) {
    case DataType::kFloat16: submit<__half>(args); break;
    case DataType::kBFloat16: submit<__maca_bfloat16>(args); break;
    case DataType::kFloat32: submit<float>(args); break;
    case DataType::kFloat64: submit<double>(args); break;
    default: throw std::logic_error("invalid prepared MRoPE dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }

private:
  template <class T> void submit(Contract::Args &args) const {
    if (args.p.dtype() == DataType::kInt32)
      launch<T, std::int32_t>(args);
    else
      launch<T, std::int64_t>(args);
  }

  template <class T, class P> void launch(Contract::Args &args) const {
    const bool axes = args.p.ndim() == 2;
    const auto head = attrs_.head_size;
    MropeKernel<device, T, P><<<static_cast<unsigned>(args.q.size(0)), 256, 0,
                               static_cast<mcStream_t>(stream_)>>>(
        static_cast<T *>(args.qo.data()), static_cast<T *>(args.ko.data()),
        static_cast<const T *>(args.q.data()), static_cast<const T *>(args.k.data()),
        static_cast<const T *>(args.cos.data()), static_cast<const T *>(args.sin.data()),
        static_cast<const P *>(args.p.data()), args.q.size(1) / head, args.k.size(1) / head,
        head, attrs_.rotary_dim, args.qo.stride(0), args.ko.stride(0), args.q.stride(0),
        args.k.stride(0), args.cos.stride(0), args.sin.stride(0), axes ? args.p.stride(0) : 0,
        args.p.stride(-1), args.cos.size(0), attrs_.sections_t, attrs_.sections_h, attrs_.sections_w,
        axes, attrs_.interleaved);
  }

  Contract::Metadata prepared_;
  Contract::Attrs attrs_;
  mcCtx_t owner_{};
};

struct Mapping : compat::MropeCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &attrs) {
    auto supported = qualify(context, args, attrs, false);
    if (!supported || !args.q.size(0))
      return supported;
    mcCtx_t current{};
    return owning_context(context, current);
  }
};

struct metax_mrope final {
  static void publish(sdk::Registry &registry);
};

void metax_mrope::publish(sdk::Registry &registry) {
  compat::add_overload<Mrope, NativeMrope, Mapping::Invocation>(
      registry, "Mrope", provider_id, device, 0);
  compat::add_canonical_native_view<Mrope, NativeMrope, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_mrope)
