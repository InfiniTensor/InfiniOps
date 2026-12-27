#ifdef INFINIOPS_ASCEND_FOREACH_OPTIMIZER
#include <infini/ops/contracts/foreach_lerp_scalar.h>
#include <aclnnop/aclnn_foreach_lerp_scalar.h>
#include <infini/ops/contracts/foreach_addcmul_scalar.h>
#include <aclnnop/aclnn_foreach_addcmul_scalar_v2.h>
#include <infini/ops/contracts/foreach_add_scalar.h>
#include <aclnnop/aclnn_foreach_add_scalar_v2.h>
#include <infini/ops/contracts/foreach_sqrt.h>
#include <aclnnop/aclnn_foreach_sqrt.h>
#endif
#include <infini/ops/contracts/foreach_add.h>
#ifdef INFINIOPS_ASCEND_FOREACH_SCALED_ADD
#include "../../ascendc/foreach_quotient/arithmetic.h"
#endif
#include <infini/ops/contracts/foreach_mul_scalar.h>
#include "../common/status.h"
#include "../common/first_query_guard.h"
#include "../../common/stream_context.h"
#include <aclnnop/aclnn_foreach_add_list_v2.h>
#include <aclnnop/aclnn_foreach_mul_scalar_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <type_traits>

namespace {
using namespace infini::ops;
using infini::ops::ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
constexpr std::size_t chunk_size = 24;

#ifdef INFINIOPS_ASCEND_FOREACH_CANN91_PREVIEW
using Binding = infini::ops::ascend::StreamBinding<aclrtStreamGetId>;
#else
using Binding = infini::ops::ascend::StreamBinding<nullptr>;
#endif
infini::ops::ascend::aclnn::FirstQueryGuard first_query;

aclTensorList *make_list(const std::vector<Tensor> &tensors, std::size_t first,
                         std::size_t last) {
  std::vector<const aclTensor *> descriptors;
  descriptors.reserve(last - first);
  try {
    for (std::size_t i = first; i < last; ++i) {
      const std::int64_t size = static_cast<std::int64_t>(tensors[i].numel());
      const std::int64_t stride = 1;
      auto *descriptor = aclCreateTensor(&size, 1, ACL_FLOAT, &stride,
                                         0, ACL_FORMAT_ND, &size, 1, nullptr);
      if (!descriptor) throw std::runtime_error("Ascend foreach could not create tensor descriptor");
      descriptors.push_back(descriptor);
    }
    auto *list = aclCreateTensorList(descriptors.data(), descriptors.size());
    if (!list) throw std::runtime_error("Ascend foreach could not create tensor list");
    return list; // Successful TensorList owns its descriptors.
  } catch (...) {
    for (auto *descriptor : descriptors) aclDestroyTensor(descriptor);
    throw;
  }
}

template<class Contract> class Plan final : public sdk::Implementation<Contract> {
  static constexpr bool is_add = std::is_same_v<Contract, contracts::ForeachAdd>;
#ifdef INFINIOPS_ASCEND_FOREACH_OPTIMIZER
  static constexpr bool is_sqrt = std::is_same_v<Contract, contracts::ForeachSqrt>;
  static constexpr bool ternary = std::is_same_v<Contract, contracts::ForeachAddcmulScalar>;
  static constexpr bool binary = is_add || std::is_same_v<Contract, contracts::ForeachLerpScalar>;
#else
  static constexpr bool is_sqrt = false, ternary = false, binary = is_add;
#endif
  struct Chunk {
    std::size_t first = 0, count = 0, offset = 0;
    std::uint64_t bytes = 0;
    aclTensorList *self = nullptr, *other = nullptr, *third = nullptr, *out = nullptr;
    aclOpExecutor *executor = nullptr;
  };
 public:
  Plan(const Context &ctx, const typename Contract::Args &args, const typename Contract::Attrs &attrs)
      : binding_(Binding::require(ctx)),
        worker_(std::this_thread::get_id()) {
    try {
      first_query.check();
      if constexpr (!is_sqrt) {
        float alpha = static_cast<float>(attrs.alpha);
        scalar_ = aclCreateScalar(&alpha, ACL_FLOAT);
        if (!scalar_) throw std::runtime_error("Ascend foreach could not create scalar");
      }
      for (std::size_t first = 0; first < args.self.size(); first += chunk_size) {
        const auto last = std::min(first + chunk_size, args.self.size());
        bool nonempty = false;
        for (std::size_t i = first; i < last; ++i) nonempty |= args.self[i].numel() != 0;
        if (!nonempty) continue;
        chunks_.emplace_back();
        auto &c = chunks_.back(); c.first = first; c.count = last - first;
        if constexpr (is_sqrt) c.self = make_list(args.other, first, last);
        else c.self = make_list(args.self, first, last);
        if constexpr (binary || ternary) c.other = make_list(args.other, first, last);
        if constexpr (ternary) c.third = make_list(args.third, first, last);
        c.out = make_list(args.self, first, last);
        auto gate = first_query.enter();
        aclOpExecutor *executor = nullptr;
        int status;
        if constexpr (is_add)
          status = aclnnForeachAddListV2GetWorkspaceSize(c.self, c.other, scalar_, c.out, &c.bytes, &executor);
#ifdef INFINIOPS_ASCEND_FOREACH_OPTIMIZER
        else if constexpr (std::is_same_v<Contract, contracts::ForeachLerpScalar>)
          status = aclnnForeachLerpScalarGetWorkspaceSize(c.self, c.other, scalar_, c.out, &c.bytes, &executor);
        else if constexpr (std::is_same_v<Contract, contracts::ForeachAddcmulScalar>)
          status = aclnnForeachAddcmulScalarV2GetWorkspaceSize(c.self, c.other, c.third, scalar_, c.out, &c.bytes, &executor);
        else if constexpr (std::is_same_v<Contract, contracts::ForeachAddScalar>)
          status = aclnnForeachAddScalarV2GetWorkspaceSize(c.self, scalar_, c.out, &c.bytes, &executor);
        else if constexpr (std::is_same_v<Contract, contracts::ForeachSqrt>)
          status = aclnnForeachSqrtGetWorkspaceSize(c.self, c.out, &c.bytes, &executor);
#endif
        else
          status = aclnnForeachMulScalarV2GetWorkspaceSize(c.self, scalar_, c.out, &c.bytes, &executor);
        // Until repeatability succeeds, CANN may still own the executor.
        // Keep only the descriptors it references, including the scalar
        // shared with earlier chunks. Normal unwinding releases those chunks.
        auto uncertain = [&](const char *op, int result) {
          c.self = c.other = c.third = c.out = nullptr;
          scalar_ = nullptr;
          first_query.retire(op, result);
        };
        if (status != ACL_SUCCESS && executor)
          uncertain("Ascend foreach workspace query", status);
        check(status, "query Ascend foreach workspace");
        if (!executor) throw std::runtime_error("Ascend foreach returned no executor");
        const auto marked = aclSetAclOpExecutorRepeatable(executor);
        if (marked != ACL_SUCCESS)
          uncertain("Ascend foreach executor repeatability", marked);
        c.executor = executor;
        if (workspace_ > std::numeric_limits<std::size_t>::max() - 511)
          throw std::overflow_error("Ascend foreach workspace overflow");
        c.offset = (workspace_ + 511) & ~std::size_t{511};
        if (c.bytes > std::numeric_limits<std::size_t>::max() - c.offset)
          throw std::overflow_error("Ascend foreach workspace overflow");
        workspace_ = c.offset + static_cast<std::size_t>(c.bytes);
        if (workspace_ > std::numeric_limits<std::size_t>::max() - 511)
          throw std::overflow_error("Ascend foreach alignment overflow");
      }
    } catch (...) { release(); throw; }
  }
  ~Plan() noexcept override { release(); }
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return workspace_ ? workspace_ + 511 : 0; }
  Support binding_support(const Context &ctx) const override {
    const auto active = Binding::current(ctx);
    if (worker_ != std::this_thread::get_id() || active.owner != binding_.owner ||
        active.stream != binding_.stream || active.stream_id != binding_.stream_id)
      return Support::No("Ascend foreach requires the original worker, context and stream");
    return Support::Yes();
  }
  void execute(const Context &ctx, const typename Contract::Args &args,
               const typename Contract::Attrs &) override {
    first_query.check();
    if (failed_) throw std::runtime_error("Ascend foreach Plan cannot be reused after failure");
    // RT allocations do not guarantee the vendor's 512-byte boundary.
    // Account for padding in the plan so any valid workspace lease works.
    const auto raw = reinterpret_cast<std::uintptr_t>(ctx.workspace);
    const auto padding = (-raw) & std::uintptr_t{511};
    const auto base = raw + padding;
    if (workspace_ && (!ctx.workspace || ctx.workspace_size_in_bytes < workspace_ + padding || base < raw ||
                       workspace_ > std::numeric_limits<std::uintptr_t>::max() - base))
      throw std::invalid_argument("Ascend foreach requires sufficient aligned workspace");
    const auto check_tensor = [&](const Tensor &tensor) {
      if (!tensor.numel()) return;
      const auto address = reinterpret_cast<std::uintptr_t>(tensor.data());
      const auto span = tensor.numel() * sizeof(float);
      if (workspace_ && (base <= address ? address - base < workspace_ : base - address < span))
        throw std::invalid_argument("Ascend foreach workspace must be disjoint from tensors");
    };
    for (const auto &tensor : args.self) check_tensor(tensor);
    if constexpr (binary || ternary || is_sqrt)
      for (const auto &tensor : args.other) check_tensor(tensor);
    if constexpr (ternary)
      for (const auto &tensor : args.third) check_tensor(tensor);
    try {
      for (auto &c : chunks_) {
        for (std::size_t j = 0; j < c.count; ++j) {
          const auto i = c.first + j;
          if (!args.self[i].numel()) continue;
          auto *self = const_cast<void *>(args.self[i].data());
          auto *input = self;
          if constexpr (is_sqrt) input = const_cast<void *>(args.other[i].data());
          check(aclSetDynamicInputTensorAddr(c.executor, 0, j, c.self, input), "bind foreach input");
          if constexpr (binary || ternary)
            check(aclSetDynamicInputTensorAddr(c.executor, 1, j, c.other,
                  const_cast<void *>(args.other[i].data())), "bind foreach other");
          if constexpr (ternary)
            check(aclSetDynamicInputTensorAddr(c.executor, 2, j, c.third,
                  const_cast<void *>(args.third[i].data())), "bind foreach third");
          check(aclSetDynamicOutputTensorAddr(c.executor, 0, j, c.out, self), "bind foreach output");
        }
        void *ws = c.bytes ? static_cast<std::byte *>(ctx.workspace) + padding + c.offset : nullptr;
        if constexpr (is_add) check(aclnnForeachAddListV2(ws, c.bytes, c.executor, binding_.stream), "submit foreach add");
#ifdef INFINIOPS_ASCEND_FOREACH_OPTIMIZER
        else if constexpr (std::is_same_v<Contract, contracts::ForeachLerpScalar>)
          check(aclnnForeachLerpScalar(ws, c.bytes, c.executor, binding_.stream), "submit foreach lerp_scalar");
        else if constexpr (std::is_same_v<Contract, contracts::ForeachAddcmulScalar>)
          check(aclnnForeachAddcmulScalarV2(ws, c.bytes, c.executor, binding_.stream), "submit foreach addcmul_scalar");
        else if constexpr (std::is_same_v<Contract, contracts::ForeachAddScalar>)
          check(aclnnForeachAddScalarV2(ws, c.bytes, c.executor, binding_.stream), "submit foreach add_scalar");
        else if constexpr (std::is_same_v<Contract, contracts::ForeachSqrt>)
          check(aclnnForeachSqrt(ws, c.bytes, c.executor, binding_.stream), "submit foreach sqrt");
#endif
        else check(aclnnForeachMulScalarV2(ws, c.bytes, c.executor, binding_.stream), "submit foreach multiply");
      }
    } catch (...) { failed_ = true; throw; }
  }
 private:
  void release() noexcept {
    aclrtContext caller = nullptr;
    const bool had = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller;
    const bool entered = binding_.owner && ((had && caller == binding_.owner) || aclrtSetCurrentContext(binding_.owner) == ACL_SUCCESS);
    bool released = entered;
    if (entered) for (auto &c : chunks_) if (c.executor && aclDestroyAclOpExecutor(c.executor) != ACL_SUCCESS) released = false;
    if (released) {
      for (auto &c : chunks_) {
        for (auto *list : {c.self, c.other, c.third, c.out})
          if (list) aclDestroyTensorList(list);
      }
      if (scalar_) aclDestroyScalar(scalar_);
    } else if (!chunks_.empty() || scalar_) {
      std::fprintf(stderr, "InfiniOps foreach could not release CANN resources; retaining them\n");
    }
    chunks_.clear(); scalar_ = nullptr;
    // CANN cannot restore an initially null context; leave the cleanup owner
    // current as InfiniRT's guard does. Restore any previous non-null context.
    if (entered && had && caller != binding_.owner && aclrtSetCurrentContext(caller) != ACL_SUCCESS) {
      std::fputs("InfiniOps foreach could not restore the caller's CANN context\n", stderr);
      std::terminate();
    }
  }
  Binding binding_;
  std::thread::id worker_;
  aclScalar *scalar_ = nullptr;
  std::vector<Chunk> chunks_;
  std::size_t workspace_ = 0;
  bool failed_ = false;
};

template<class Contract> void add(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const auto &args, const auto &attrs) {
#ifndef INFINIOPS_ASCEND_FOREACH_POINTWISE
      return Support::No("Ascend foreach qualification is not enabled");
#else
      // An ownership failure is terminal, not an unsupported shape that
      // permits the caller to switch to a per-tensor implementation.
      first_query.check();
      for (const auto &tensor : args.self)
        if (tensor.numel() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
          return Support::No("Ascend foreach requires at most INT32_MAX elements per entry");
#ifndef INFINIOPS_ASCEND_FOREACH_SCALED_ADD
      if constexpr (std::is_same_v<Contract, contracts::ForeachAdd>)
        if (attrs.alpha != 1.0 && attrs.alpha != -1.0)
          return Support::No("Ascend foreach add requires alpha +1 or -1");
#ifdef INFINIOPS_ASCEND_FOREACH_OPTIMIZER
      if constexpr (std::is_same_v<Contract, contracts::ForeachAddcmulScalar>) {
        if (static_cast<float>(attrs.alpha) == 1.0f)
          return Support::No("Unit-coefficient foreach addcmul requires the AscendC arithmetic kernel");
      }
#endif
#endif
      return Binding::current(ctx).owner
          ? Support::Yes() : Support::No("Ascend foreach requires qualified device, context and stream");
#endif
    },
    [](const Context &ctx, const auto &args, const auto &attrs) -> std::unique_ptr<sdk::Implementation<Contract>> {
#ifdef INFINIOPS_ASCEND_FOREACH_SCALED_ADD
      if constexpr (std::is_same_v<Contract, contracts::ForeachAdd>)
        if (attrs.alpha != 1.0 && attrs.alpha != -1.0)
          return std::make_unique<ascend::cann91::ForeachPlan<Contract, 2>>(ctx);
#ifdef INFINIOPS_ASCEND_FOREACH_OPTIMIZER
      // ACLNN rounds the product separately. The unit-coefficient contract
      // requires a single rounding of other * third + self.
      if constexpr (std::is_same_v<Contract, contracts::ForeachAddcmulScalar>)
        if (static_cast<float>(attrs.alpha) == 1.0f)
          return std::make_unique<ascend::cann91::ForeachPlan<Contract, 3, true>>(ctx);
#endif
#endif
      return std::make_unique<Plan<Contract>>(ctx, args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
struct ascend_aclnn_foreach_pointwise final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_foreach_pointwise::publish(sdk::Registry &registry) {
  add<contracts::ForeachAdd>(registry, "ascend.aclnn.foreach_add.v2.f32");
  add<contracts::ForeachMulScalar>(registry, "ascend.aclnn.foreach_mul_scalar.v2.f32");
#ifdef INFINIOPS_ASCEND_FOREACH_OPTIMIZER
  add<contracts::ForeachLerpScalar>(registry, "ascend.aclnn.foreach_lerp_scalar.f32");
  add<contracts::ForeachAddcmulScalar>(registry, "ascend.aclnn.foreach_addcmul_scalar.f32");
  add<contracts::ForeachAddScalar>(registry, "ascend.aclnn.foreach_add_scalar.f32");
  add<contracts::ForeachSqrt>(registry, "ascend.aclnn.foreach_sqrt.f32");
#endif

}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_foreach_pointwise)
