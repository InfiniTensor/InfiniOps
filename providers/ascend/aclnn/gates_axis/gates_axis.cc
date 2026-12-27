#include "../../../common/copy/strided_unary.h"
#include <infini/ops/contracts/sigmoid.h>
#include <infini/ops/contracts/sigmoid_backward.h>
#include <infini/ops/contracts/softplus.h>
#include <infini/ops/contracts/softplus_backward.h>
#include <infini/ops/contracts/cumsum.h>
#include <infini/ops/contracts/flip_axis.h>
#include "../common/launch.h"
#include <aclnnop/aclnn_sigmoid.h>
#include <aclnnop/aclnn_sigmoid_backward.h>
#include <aclnnop/aclnn_softplus.h>
#include <aclnnop/aclnn_softplus_backward.h>
#include <aclnnop/aclnn_cumsum.h>
#include <aclnnop/aclnn_flip.h>

#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using namespace infini::ops::contracts;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

template <class C>
constexpr bool backward = std::is_same_v<C, SigmoidBackward> || std::is_same_v<C, SoftplusBackward>;

template <class C> class Plan final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  PlanScratch scratch_;
  AclTensorCache input_, output_, grad_;
  float beta_ = 0, threshold_ = 0;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> b_{nullptr, aclDestroyScalar};
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> t_{nullptr, aclDestroyScalar};
  std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> dims_{nullptr, aclDestroyIntArray};
public:
  explicit Plan(const Args &a, const Attrs &at) {
    if (!a.input.numel()) return;
    input_ = AclTensorCache(a.input);
    if constexpr (backward<C>) {
      grad_ = AclTensorCache(a.grad_output);
      output_ = AclTensorCache(a.grad_input);
    } else {
      output_ = AclTensorCache(a.out);
    }
    if constexpr (std::is_same_v<C, Softplus> || std::is_same_v<C, SoftplusBackward>) {
      beta_ = static_cast<float>(at.beta);
      threshold_ = static_cast<float>(at.threshold);
      b_.reset(aclCreateScalar(&beta_, ACL_FLOAT));
      t_.reset(aclCreateScalar(&threshold_, ACL_FLOAT));
      if (!b_ || !t_) throw std::runtime_error("Ascend Softplus scalar creation failed");
    }
    if constexpr (std::is_same_v<C, FlipAxis>) {
      dims_.reset(aclCreateIntArray(&at.axis, 1));
      if (!dims_) throw std::runtime_error("Ascend FlipAxis dimension allocation failed");
    }
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Args &a, const Attrs &at) override {
    if (!a.input.numel()) return;
    auto *x = bind(input_, a.input);
    const auto stream = static_cast<aclrtStream>(ctx.stream);
    auto submit = [&](const char *label, auto query, auto launch, auto... parameters) {
      uint64_t bytes = 0;
      aclOpExecutor *exec = nullptr;
      check(query(parameters..., &bytes, &exec), label);
      if (!exec) throw std::runtime_error(std::string(label) + " returned no executor");
      // This family is eager-only. Keep the native capture-aware pool for
      // raw callers. Managed callers charge scratch to their own RT client.
      if (scratch_.bind(ctx, bytes, 32)) {
        check(launch(bytes ? scratch_.data() : nullptr, bytes, exec, stream), label);
      } else {
        auto &scratch = GetWorkspacePool().Ensure(stream, bytes);
        check(launch(scratch.buf, bytes, exec, stream), label);
      }
    };
    if constexpr (backward<C>) {
      auto *dy = bind(grad_, a.grad_output);
      auto *dx = bind(output_, a.grad_input);
      if constexpr (std::is_same_v<C, SigmoidBackward>)
        submit("aclnnSigmoidBackward", aclnnSigmoidBackwardGetWorkspaceSize, aclnnSigmoidBackward,
               dy, x, dx);
      else
        submit("aclnnSoftplusBackward", aclnnSoftplusBackwardGetWorkspaceSize, aclnnSoftplusBackward,
               dy, x, b_.get(), t_.get(), dx);
    } else {
      auto *y = bind(output_, a.out);
      if constexpr (std::is_same_v<C, Sigmoid>)
        submit("aclnnSigmoid", aclnnSigmoidGetWorkspaceSize, aclnnSigmoid, x, y);
      else if constexpr (std::is_same_v<C, Softplus>)
        submit("aclnnSoftplus", aclnnSoftplusGetWorkspaceSize, aclnnSoftplus, x, b_.get(), t_.get(), y);
      else if constexpr (std::is_same_v<C, Cumsum>)
        submit("aclnnCumsum", aclnnCumsumGetWorkspaceSize, aclnnCumsum, x, at.axis,
               ToAclDtype(a.input.dtype()), y);
      else if constexpr (std::is_same_v<C, FlipAxis>)
        submit("aclnnFlip", aclnnFlipGetWorkspaceSize, aclnnFlip, x, dims_.get(), y);
    }
  }
};

template<class C> void add_plan(sdk::Registry &r, std::string id) {
  id += C::hash;
  r.add<C>({id, C::hash,
    [](const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
      int current = -1;
      if (ctx.device.type() != device || !ctx.stream || aclrtGetDevice(&current) != ACL_SUCCESS ||
          current != ctx.device.index() || a.input.ndim() > 8 || !a.input.IsContiguous())
        return Support::No("Ascend gates and axis operations need dense input and active stream");
      const auto dtype = a.input.dtype();
      if constexpr (std::is_same_v<C, Cumsum>) {
        if (dtype != DataType::kInt32 && dtype != DataType::kInt64 &&
            dtype != DataType::kFloat32)
          return Support::No("Ascend Cumsum supports INT32, INT64 and FP32");
      } else if constexpr (std::is_same_v<C, FlipAxis>) {
        if (dtype != DataType::kFloat32 && dtype != DataType::kInt64)
          return Support::No("Ascend FlipAxis supports INT64 and FP32");
      } else if (dtype != DataType::kFloat32 && dtype != DataType::kBFloat16) {
        return Support::No("Ascend gates support BF16 and FP32");
      }
      if constexpr (backward<C>) {
        if (!a.grad_output.IsContiguous() || !a.grad_input.IsContiguous())
          return Support::No("Ascend gate gradients must be contiguous");
      } else if (!a.out.IsContiguous()) {
        return Support::No("Ascend gates and axis operations require dense output");
      }
      return Support::Yes();
    },
    [](const Context &, const typename C::Args &a, const typename C::Attrs &at) {
      return std::make_unique<Plan<C>>(a, at);
    }, device});
  r.set_default<C>(device, id);
}
struct ascend_aclnn_gates_axis final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_gates_axis::publish(sdk::Registry &r) {
  movement::register_strided<Sigmoid, Plan<Sigmoid>>(r, device, "ascend.aclnn.views.");
  add_plan<Sigmoid>(r, "ascend.aclnn.sigmoid:");
  add_plan<SigmoidBackward>(r, "ascend.aclnn.sigmoid_backward:");
  add_plan<Softplus>(r, "ascend.aclnn.softplus:");
  add_plan<SoftplusBackward>(r, "ascend.aclnn.softplus_backward:");
  add_plan<Cumsum>(r, "ascend.aclnn.cumsum:");
  add_plan<FlipAxis>(r, "ascend.aclnn.flip_axis:");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_gates_axis)
