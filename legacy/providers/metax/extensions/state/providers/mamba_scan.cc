#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>

#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/selective_scan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

#include "context.h"

namespace {
using namespace infini::ops;
using Contract = contracts::SelectiveScan;
using Key = MambaSelectiveScan;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.mamba_selective_scan.0";
constexpr unsigned threads = 256;

namespace mamba_scan_detail {
template <Device::Type>
struct Caster {
  template <class To, class From>
  __device__ static To Cast(From value) { return static_cast<To>(value); }
};
} // namespace mamba_scan_detail

#include "mamba_scan_device.inl"

std::array<Tensor, 10> tensor_views(const Contract::Args &args) {
  return {args.output, args.x, args.dt, args.b, args.c, args.a_log,
          args.d, args.gate, args.dt_bias, args.state};
}

Support qualify_layout(const Contract::Args &args) {
  try {
    Key::ValidateMetadata(tensor_views(args));
    return Support::Yes();
  } catch (const std::invalid_argument &error) {
    return Support::No(error.what());
  } catch (const std::overflow_error &error) {
    return Support::No(error.what());
  }
}

std::size_t native_grid_capacity(Device owner) {
  int blocks = 0, thread_limit = 0;
  if (mcDeviceGetAttribute(&blocks, mcDeviceAttributeMaxGridDimX, owner.index()) != mcSuccess ||
      mcDeviceGetAttribute(&thread_limit, mcDeviceAttributeMaxThreadsPerBlock, owner.index()) != mcSuccess ||
      blocks <= 0 || thread_limit < static_cast<int>(threads))
    throw std::invalid_argument("MetaX Mamba scan exceeds native launch limits");
  return static_cast<std::size_t>(std::min(blocks, 65535)) * threads;
}

class NativeScan final : public Key {
public:
  NativeScan(Tensor out, const Tensor x, const Tensor dt, const Tensor b, const Tensor c,
             const Tensor a_log, const Tensor d, const Tensor gate, const Tensor dt_bias, Tensor state)
      : Key(out, x, dt, b, c, a_log, d, gate, dt_bias, state),
        metadata_{out, x, dt, b, c, a_log, d, gate, dt_bias, state},
        capacity_(native_grid_capacity(x.device())) {}

  static bool supports(Tensor out, const Tensor x, const Tensor dt, const Tensor b, const Tensor c,
                       const Tensor a_log, const Tensor d, const Tensor gate, const Tensor dt_bias, Tensor state) {
    const Contract::Args args{out, x, dt, b, c, a_log, d, gate, dt_bias, state};
    return Contract::validate(Context(x.device()), args, {}, true) && qualify_layout(args);
  }

  void operator()(Tensor out, const Tensor x, const Tensor dt, const Tensor b, const Tensor c,
                  const Tensor a_log, const Tensor d, const Tensor gate, const Tensor dt_bias, Tensor state) const override {
    std::array<Tensor, 10> views{out, x, dt, b, c, a_log, d, gate, dt_bias, state};
    for (std::size_t i = 0; i < views.size(); ++i)
      if (!std::equal_to<Tensor>{}(views[i], metadata_[i]) || (views[i].numel() && !views[i].data()))
        throw std::invalid_argument("MetaX Mamba scan metadata changed or nonempty storage is null");
    if (!layout_.batch || !layout_.length || !layout_.channels)
      return;

    Context context(device_);
    context.stream = stream_;
    const auto live = metax_state::qualify_context(context);
    if (!live)
      throw std::invalid_argument(live.reason);
    switch (dtype_) {
      case DataType::kFloat32: submit<float>(views); break;
      case DataType::kFloat16: submit<__half>(views); break;
      case DataType::kBFloat16: submit<__maca_bfloat16>(views); break;
      default: throw std::logic_error("invalid prepared MetaX Mamba scan dtype");
    }
  }

private:
  template <class T>
  void submit(std::array<Tensor, 10> &views) const {
    if (views[5].dtype() == DataType::kFloat32)
      run<T, float>(views);
    else
      run<T, T>(views);
  }

  template <class T, class P>
  void run(std::array<Tensor, 10> &views) const {
    const auto total = layout_.batch * layout_.channels;
    for (std::size_t first = 0; first < total;) {
      const auto count = std::min(capacity_, total - first);
      const auto blocks = static_cast<unsigned>((count + threads - 1) / threads);
      if (layout_.contiguous)
        launch<T, P, true>(views, blocks, first);
      else
        launch<T, P, false>(views, blocks, first);
      const auto status = mcPeekAtLastError();
      if (status != mcSuccess)
        throw std::runtime_error(mcGetErrorString(status));
      first += count;
    }
  }

  template <class T, class P, bool Contiguous>
  void launch(std::array<Tensor, 10> &v, unsigned blocks, std::size_t first) const {
    const auto stream = static_cast<mcStream_t>(stream_);
    mamba_scan_detail::Scan<device, T, P, Contiguous><<<blocks, threads, 0, stream>>>(
        static_cast<T *>(v[0].data()), static_cast<const T *>(v[1].data()),
        static_cast<const T *>(v[2].data()), static_cast<const T *>(v[3].data()),
        static_cast<const T *>(v[4].data()), static_cast<const P *>(v[5].data()),
        static_cast<const P *>(v[6].data()), static_cast<const T *>(v[7].data()),
        static_cast<const T *>(v[8].data()), static_cast<float *>(v[9].data()), layout_, first);
  }

  const std::array<Tensor, 10> metadata_;
  const std::size_t capacity_;
};

struct Mapping : compat::MambaSelectiveScanToSelectiveScanCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
    const auto valid = qualify_layout(args);
    return valid ? metax_state::qualify_context(context) : valid;
  }
};

struct metax_state_mamba_scan final {
  static void publish(sdk::Registry &registry);
};

void metax_state_mamba_scan::publish(sdk::Registry &registry) {
  compat::add_overload<Key, NativeScan, Mapping::Invocation>(
      registry, "MambaSelectiveScan", provider_id, device, 0);
  compat::add_canonical_native_view<Key, NativeScan, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_state_mamba_scan)
