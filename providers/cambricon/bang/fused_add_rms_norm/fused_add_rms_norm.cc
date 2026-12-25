#include <infini/ops/contracts/fused_add_rms_norm.h>

#include "submission.h"

#include <algorithm>
#include <limits>

#ifdef INFINIOPS_MLU_RMS_VARIANTS
#include "rows.h"
#endif

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
constexpr auto device = Device::Type::kCambricon;

bool has_uniform_rows(const Tensor &tensor) {
  if (tensor.stride(-1) != 1)
    return false;
  for (std::size_t i = 0; i + 2 < tensor.ndim(); ++i) {
    const auto stride = static_cast<std::size_t>(tensor.stride(i + 1));
    if ((stride && tensor.size(i + 1) > std::numeric_limits<std::size_t>::max() / stride) ||
        static_cast<std::size_t>(tensor.stride(i)) != tensor.size(i + 1) * stride)
      return false;
  }
  return true;
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  if (args.input.ndim() < 2 || !has_uniform_rows(args.input) ||
      !has_uniform_rows(args.residual) || (args.weight && args.weight->stride(0) != 1))
    return Support::No("Cambricon fused residual RMS requires rank at least two, uniform rows and contiguous weights");
  return Support::Yes();
}

class FusedAddRmsNormKernel final : public sdk::Implementation<Contract> {
public:
  explicit FusedAddRmsNormKernel(const Contract::Args &args)
      : layout_{args.input.numel() / args.input.size(-1), args.input.size(-1),
                args.input.stride(-2), args.residual.stride(-2)},
        submission_(args.input.device()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(context.stream, layout_, args.input, args.residual, args.weight,
                    attrs.epsilon);
  }

private:
  cambricon::FusedAddRmsNormLayout layout_;
  cambricon::FusedAddRmsNormSubmission submission_;
};

#ifdef INFINIOPS_MLU_RMS_VARIANTS
Support resident_support(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (!supports(ctx, a, attrs) || a.input.dtype() != DataType::kFloat32 ||
      !a.weight || !a.input.IsContiguous() || !a.residual.IsContiguous() ||
      !a.weight->IsContiguous() || !a.input.numel() || a.input.size(-1) % 128 ||
      a.input.size(-1) > cambricon::kResidentRmsWidth)
    return Support::No("resident BANG RMS requires dense weighted FP32 rows in aligned NRAM tiles");
  int current = -1;
  if (cnrtGetDevice(&current) != cnrtSuccess || current != ctx.device.index())
    return Support::No("wrong MLU device");
  return Support::Yes();
}

class ResidentRows final : public sdk::Implementation<Contract> {
public:
  ResidentRows(Device device, std::size_t rows, bool block)
      : type_(block ? cnrtFuncTypeBlock : cnrtFuncTypeUnion1) {
    int cores = 0, clusters = 0;
    if (cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, device.index()) != cnrtSuccess ||
        cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, device.index()) != cnrtSuccess ||
        cores <= 0 || clusters <= 0)
      throw std::runtime_error("invalid BANG cluster geometry");
    dim_.x = block ? std::min(rows, std::size_t(cores) * clusters) : cores;
    dim_.y = block ? 1 : clusters;
    dim_.z = 1;
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    int current = -1;
    if (cnrtGetDevice(&current) != cnrtSuccess || current != ctx.device.index() ||
        cnrtGetLastError() != cnrtSuccess)
      throw std::runtime_error("BANG resident RMS device or prior error");
    const auto width = a.input.size(-1);
    if (cambricon::launch_resident_rms(dim_, type_, static_cast<cnrtQueue_t>(ctx.stream),
          static_cast<float *>(const_cast<void *>(a.input.data())),
          static_cast<float *>(const_cast<void *>(a.residual.data())),
          static_cast<const float *>(a.weight->data()), a.input.numel() / width,
          width, attrs.epsilon) != cnrtSuccess)
      throw std::runtime_error("BANG resident RMS launch failed");
  }

private:
  cnrtFunctionType_t type_;
  cnrtDim3_t dim_{};
};
#endif

struct cambricon_bang_fused_add_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_fused_add_rms_norm::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.fused_add_rms_norm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<FusedAddRmsNormKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
#ifdef INFINIOPS_MLU_RMS_VARIANTS
  for (bool block : {true, false}) {
    const std::string name = block ? "cambricon.bang.fused_add_rms_norm.resident.block"
                                    : "cambricon.bang.fused_add_rms_norm.resident.all";
    registry.add<Contract>({
        name, Contract::hash, resident_support,
        [block](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
          const auto rows = args.input.numel() / args.input.size(-1);
          return std::make_unique<ResidentRows>(ctx.device, rows, block);
        }, device});
  }
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_fused_add_rms_norm)
