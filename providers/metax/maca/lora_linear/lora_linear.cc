#include <infini/ops/contracts/lora_linear.h>
#include <infini/ops/contracts/lora_linear_backward.h>

#include "../common/primary_handle.h"
#include "../gemm/submission.h"
#include "../stream_context.h"
#include "rank8.h"

#include <cstdint>
#include <limits>
#include <type_traits>

namespace {
using namespace infini::ops;
using Forward = contracts::LoraLinear;
using Backward = contracts::LoraLinearBackward;

struct Blas {
  using Handle = mcblasHandle_t;
  static constexpr const char *name = "LoRA";
  static constexpr auto success = MCBLAS_STATUS_SUCCESS;
  static constexpr auto create = mcblasCreate;
  static constexpr auto destroy = mcblasDestroy;
};

BF *data(const Tensor &v) { return static_cast<BF *>(const_cast<void *>(v.data())); }
bool packed(const Tensor &v) { return reinterpret_cast<std::uintptr_t>(v.data()) % 16 == 0; }

void check_launch() {
  const auto status = mcGetLastError();
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

// Match the native small GEMM domain. Changing the reduction tree at this
// boundary can change the BF16 product before residual cancellation.
constexpr std::size_t small = 1u << 24;

template<class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  const auto t = a.x.size(0), h = a.w.size(0), f = a.x.size(1);
  if (a.a.size(0) != 8 || t > 2048 || f > 32768 || h > 32768 || f % 8 ||
      t * h * 8 > small || t * h * f <= small)
    return Support::No("MetaX LoRA requires a BLAS base and a small rank-eight adapter");
  bool valid = true;
  Op::visit_tensors(a, [&](const char *, const Tensor &v, auto) {
    valid = valid && v.IsContiguous() && v.stride(1) == 1 &&
            v.stride(0) == static_cast<Tensor::Stride>(v.size(1)) && v.device() == ctx.device &&
            reinterpret_cast<std::uintptr_t>(v.data()) % alignof(BF) == 0;
  });
  if (!valid) return Support::No("MetaX LoRA requires dense BF16 matrices");
  if (!metax::owns_stream(ctx) ||
      !metax::is_active_primary<Blas>(ctx.device.index(), metax::current_context()))
    return Support::No("MetaX LoRA requires an explicit stream on the active primary context");
  return Support::Yes();
}

template<class Op>
class Plan final : public sdk::Implementation<Op> {
  const metax::ContextIdentity owner_ = metax::current_context();
  const int t, f, h;
  const bool narrow;
  std::size_t bytes = 0;

  static void mm(mcblasHandle_t handle, const Tensor &left, const Tensor &right,
                 const Tensor &out, bool ta, bool tb) {
    metax::GemmSubmission(left, right, out, ta).run(handle, left, right, out, ta, tb, 1.f, 0.f);
  }

public:
  explicit Plan(const typename Op::Args &a)
      : t(a.x.size(0)), f(a.x.size(1)), h(a.w.size(0)), narrow(t * f * 8 <= small) {
    if constexpr (std::is_same_v<Op, Backward>)
      bytes = sizeof(BF) * t * 8;
  }

  std::size_t workspace_size_in_bytes() const override { return bytes; }

  Support binding_support(const Context &) const override {
    if (!(owner_ == metax::current_context()))
      return Support::No("MetaX LoRA requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &v) override {
    if (bytes) {
      const auto p = reinterpret_cast<std::uintptr_t>(ctx.workspace);
      if (p % 16 || p > std::numeric_limits<std::uintptr_t>::max() - bytes)
        throw std::invalid_argument("MetaX LoRA requires aligned workspace");
      Op::visit_tensors(a, [&](const char *, const Tensor &m, auto) {
        const auto q = reinterpret_cast<std::uintptr_t>(m.data());
        if (p < q + sizeof(BF) * m.numel() && q < p + bytes)
          throw std::invalid_argument("MetaX LoRA workspace overlaps a tensor");
      });
    }
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto handle = metax::primary_handle<Blas>(ctx.device.index(), owner_);
    metax::GemmSubmission::bind_stream(handle, stream);
    if constexpr (std::is_same_v<Op, Forward>) {
      mm(handle, a.x, a.w, a.y, false, true);
      if (!narrow) {
        mm(handle, a.x, a.a, a.z, false, true);
      } else {
        if (packed(a.x) && packed(a.a))
          down<true><<<t, 8, 0, stream>>>(data(a.x), data(a.a), data(a.z), f);
        else
          down<false><<<t, 8, 0, stream>>>(data(a.x), data(a.a), data(a.z), f);
        check_launch();
      }
      const dim3 grid((h + 127) / 128, (t + 3) / 4);
      if (packed(a.z) && packed(a.b0))
        residual<true><<<grid, 128, 0, stream>>>(data(a.z), data(a.b0), data(a.y), t, h, v.scale);
      else
        residual<false><<<grid, 128, 0, stream>>>(data(a.z), data(a.b0), data(a.y), t, h, v.scale);
    } else {
      auto *scratch = static_cast<BF *>(ctx.workspace);
      const Tensor dz(scratch, {std::size_t(t), 8}, DataType::kBFloat16, ctx.device);
      if (a.dx) mm(handle, a.dy, a.w, *a.dx, false, false);
      // Each 32-thread group owns four complete rank-eight rows. Recheck
      // alignment on every execution, including after a plan rebind.
      const int blocks = (t + h + 3) / 4;
      if (h % 8 == 0 && packed(a.dy))
        gradients<true><<<blocks, 32, 0, stream>>>(
            data(a.dy), data(a.b0), data(a.z), scratch, data(a.db0), t, h, v.scale);
      else
        gradients<false><<<blocks, 32, 0, stream>>>(
            data(a.dy), data(a.b0), data(a.z), scratch, data(a.db0), t, h, v.scale);
      check_launch();
      if (narrow) {
        gradient_a<<<dim3((f + 127) / 128, 8), 128, 0, stream>>>(scratch, data(a.x), data(a.da), t, f);
        check_launch();
      } else {
        mm(handle, dz, a.x, a.da, true, false);
      }
      // Keep the eight-term dot in increasing order at every size. Even
      // exact BF16 halfway cases can round differently with BLAS at K=8.
      if (a.dx) {
        const dim3 grid((f + 255) / 256, (t + 3) / 4);
        const auto address = reinterpret_cast<std::uintptr_t>(data(a.a)) |
                             reinterpret_cast<std::uintptr_t>(data(*a.dx));
        if (address % 4 == 0)
          input_gradient<true><<<grid, 128, 0, stream>>>(scratch, data(a.a), data(*a.dx), t, f);
        else
          input_gradient<false><<<grid, 128, 0, stream>>>(scratch, data(a.a), data(*a.dx), t, f);
      }
    }
    check_launch();
  }
};

template<class Op>
void publish_rank8(sdk::Registry &registry) {
  registry.add<Op>({
      std::string("metax.maca.rank8.") + Op::key, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &a, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>(a);
      }, Device::Type::kMetax});
}

struct MetaxLora {
  static void publish(sdk::Registry &registry);
};

void MetaxLora::publish(sdk::Registry &registry) {
  publish_rank8<Forward>(registry);
  publish_rank8<Backward>(registry);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, MetaxLora)
