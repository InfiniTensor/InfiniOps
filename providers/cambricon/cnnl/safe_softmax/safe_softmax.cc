#include <infini/ops/contracts/safe_softmax.h>
#include "../softmax/submission.h"
#include "repair.h"

#include <climits>
#include <cstring>

namespace {
using namespace infini::ops;
using Op = contracts::SafeSoftmax;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &attrs) {
  if (ctx.device.type() != device || !ctx.stream || a.input.device() != ctx.device ||
      a.out.device() != ctx.device || a.input.dtype() != DataType::kFloat32 ||
      a.out.dtype() != DataType::kFloat32 || !a.input.IsContiguous() || !a.out.IsContiguous() ||
      a.input.ndim() != 2 || (attrs.dim != -1 && attrs.dim != 1) ||
      a.input.size(1) > cambricon::safe_max_width || a.input.numel() > INT_MAX / sizeof(float) ||
      reinterpret_cast<std::uintptr_t>(a.input.data()) % alignof(float) ||
      reinterpret_cast<std::uintptr_t>(a.out.data()) % alignof(float))
    return Support::No("CNNL SafeSoftmax requires dense FP32 matrices on the last axis");
  int current = -1;
  if (cnrtGetDevice(&current) != cnrtSuccess || current < 0 ||
      static_cast<std::size_t>(current) != ctx.device.index())
    return Support::No("CNNL SafeSoftmax requires a queue on the current device");
  int major = 0, minor = 0, patch = 0;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  if (major != 2 || minor != 2 || patch != 14 ||
      cnrtGetDeviceProperties(&prop, current) != cnrtSuccess ||
      std::strcmp(prop.name, "MLU590-M9D") != 0)
    return Support::No("SafeSoftmax qualified on MLU590-M9D with CNNL 2.2.14");
  return Support::Yes();
}

class Forward final : public sdk::Implementation<Op> {
  cambricon::SoftmaxSubmission<true> softmax_;

public:
  explicit Forward(const Args &a) : softmax_(a.input, 1, a.out) {}

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.input.numel()) return;
    softmax_.execute(ctx.stream, nullptr, 0, a.input, a.out);
    cambricon::repair_masked_rows(a.input.data(), const_cast<void *>(a.out.data()),
        static_cast<int>(a.input.size(0)), static_cast<int>(a.input.size(1)),
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};

struct cambricon_cnnl_safe_softmax final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_safe_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.safe_softmax:") + Op::hash;
  registry.add<Op>({id, Op::hash, supports,
      [](const Context &, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<Forward>(a);
      }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_safe_softmax)
