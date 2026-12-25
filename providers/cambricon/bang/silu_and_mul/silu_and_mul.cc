#include <infini/ops/contracts/silu_and_mul.h>

#include "launch.h"
#include "dispatcher.h"
#include "native/cambricon/data_type_.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  const auto dtype = args.out.dtype();
  if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32)
    return Support::No("Cambricon fused SiLU requires FP16, BF16 or FP32 storage");
  if (args.out.ndim() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("Cambricon fused SiLU rank exceeds the BANG launcher domain");
  return Support::Yes();
}

class SiluAndMulKernel final : public sdk::Implementation<Contract> {
public:
  explicit SiluAndMulKernel(const Contract::Args &args)
      : shape_(args.out.shape()), input_strides_(args.input.strides()),
        out_strides_(args.out.strides()), elements_(args.out.numel()),
        width_(args.out.size(-1)),
        contiguous_(args.input.IsContiguous() && args.out.IsContiguous()) {
    if (elements_) {
      int cores = 0, clusters = 0;
      const auto index = args.input.device().index();
      (void)cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, index);
      (void)cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, index);
      grid_ = {static_cast<unsigned>(cores), static_cast<unsigned>(clusters), 1};
    }
  }

  std::size_t workspace_size_in_bytes() const override {
    return !elements_ || contiguous_ ? 0 :
        shape_.size() * (sizeof(std::size_t) + 2 * sizeof(std::ptrdiff_t));
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!elements_)
      return;
    using Types = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>;
    DispatchFunc<device, Types>(args.out.dtype(), [&](auto tag) {
      using Storage = typename decltype(tag)::type;
      cambricon::LaunchSiluAndMulFp32<Storage>(
          static_cast<cnrtQueue_t>(context.stream), grid_, args.input.data(),
          const_cast<void *>(args.out.data()), context.workspace, shape_.data(),
          input_strides_.data(), out_strides_.data(), static_cast<int>(shape_.size()),
          elements_, width_, contiguous_);
    }, "CambriconSingleRoundingSilu");
  }

private:
  Tensor::Shape shape_;
  Tensor::Strides input_strides_, out_strides_;
  std::size_t elements_, width_;
  bool contiguous_;
  cnrtDim3_t grid_{};
};

struct cambricon_bang_silu_and_mul final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_silu_and_mul::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.silu_and_mul.fp32:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SiluAndMulKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_silu_and_mul)
