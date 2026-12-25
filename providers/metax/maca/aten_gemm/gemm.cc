#include <infini/ops/contracts/gemm.h>

#include "submission.h"
#include "torch/metax/c10.h"
#include "torch/tensor_.h"

#include <ATen/ops/addmm.h>
#include <ATen/ops/baddbmm.h>
#include <ATen/ops/matmul.h>

#include <cmath>

namespace infini::ops::metax {

template <Device::Type DeviceType>
void submit_aten_gemm(int ordinal, AtenGemmView a, AtenGemmView b, AtenGemmView y,
                     float alpha, float beta, bool trans_a, bool trans_b) {
  const auto view = [ordinal](AtenGemmView binding) {
    return ToAtenTensor<DeviceType>(const_cast<void *>(binding.data), binding.shape,
                                    binding.strides, binding.dtype, ordinal);
  };
  auto left = view(a);
  auto right = view(b);
  auto out = view(y);
  if (trans_a)
    left = left.transpose(-2, -1);
  if (trans_b)
    right = right.transpose(-2, -1);
  if (alpha == 0.f) {
    out.mul_(beta);
    return;
  }
  if constexpr (DeviceType == Device::Type::kCpu) {
    if (left.dim() == 2)
      at::addmm_out(out, out, left, right, beta, alpha);
    else
      at::baddbmm_out(out, out, left, right, beta, alpha);
  } else {
    auto product = at::matmul(left, right);
    if (beta == 0.f) {
      // The pinned MACA route rounds the product to storage before scaling.
      out.copy_(product);
      out.mul_(alpha);
      return;
    }
    out.mul_(beta);
    out.add_(product, alpha);
  }
}

template void submit_aten_gemm<Device::Type::kCpu>(int, AtenGemmView, AtenGemmView,
                                                  AtenGemmView, float, float, bool, bool);
template void submit_aten_gemm<Device::Type::kMetax>(int, AtenGemmView, AtenGemmView,
                                                    AtenGemmView, float, float, bool, bool);

namespace {
using Contract = contracts::Gemm;

template <Device::Type DeviceType> class AtenGemmPlan final : public sdk::Implementation<Contract> {
public:
  explicit AtenGemmPlan(const Contract::Args &args)
      : a_shape_(args.a.shape()), b_shape_(args.b.shape()), y_shape_(args.y.shape()),
        a_strides_(args.a.strides()), b_strides_(args.b.strides()), y_strides_(args.y.strides()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const int ordinal = context.device.index();
    const auto submit = [&] {
      submit_aten_gemm<DeviceType>(ordinal, {args.a.data(), a_shape_, a_strides_, args.a.dtype()},
          {args.b.data(), b_shape_, b_strides_, args.b.dtype()},
          {args.y.data(), y_shape_, y_strides_, args.y.dtype()}, attrs.alpha.value_or(1.0f),
          0.0f, attrs.trans_a.value_or(0) != 0, attrs.trans_b.value_or(0) != 0);
    };
    if constexpr (DeviceType == Device::Type::kMetax) {
      const typename C10<DeviceType>::StreamGuard guard{
          C10<DeviceType>::GetStreamFromExternal(context.stream, ordinal)};
      submit();
    } else {
      submit();
    }
  }

private:
  const Tensor::Shape a_shape_, b_shape_, y_shape_;
  const Tensor::Strides a_strides_, b_strides_, y_strides_;
};

Support qualify(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
    return Support::No("GEMM implementation only qualifies the default reduction policy");
  const auto alpha = attrs.alpha.value_or(1.0f);
  if (attrs.full_fp32 || alpha == 0 || !std::isfinite(alpha))
    return Support::No("ATen GEMM requires default precision and finite nonzero alpha");
  if (args.a.dtype() != args.y.dtype() || args.b.dtype() != args.y.dtype() ||
      args.a.ndim() != args.y.ndim() || args.b.ndim() != args.y.ndim() ||
      (args.y.ndim() == 3 && (args.a.size(0) != args.y.size(0) || args.b.size(0) != args.y.size(0))))
    return Support::No("ATen GEMM requires matching dtypes and equal batch extents");
  if (context.device.type() == Device::Type::kCpu && (context.device.index() != 0 || context.stream))
    return Support::No("ATen CPU execution requires device zero and a null stream");
  return Support::Yes();
}

template <Device::Type DeviceType> void add_route(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({
      std::string(id) + ":" + Contract::hash, Contract::hash, qualify,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<AtenGemmPlan<DeviceType>>(args);
      },
      DeviceType});
}

struct metax_maca_aten_gemm final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_aten_gemm::publish(sdk::Registry &registry) {
  add_route<Device::Type::kCpu>(registry, "cpu.aten.gemm");
  add_route<Device::Type::kMetax>(registry, "metax.aten.gemm");
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_aten_gemm = ::infini::ops::metax::metax_maca_aten_gemm;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_aten_gemm)
