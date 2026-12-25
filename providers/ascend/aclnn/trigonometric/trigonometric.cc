#include <infini/ops/contracts/cos.h>
#include <infini/ops/contracts/sin.h>
#include "../common/launch.h"
#include "../common/first_query_guard.h"
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_cos.h>
#include <aclnnop/aclnn_sin.h>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
ascend::aclnn::FirstQueryGuard first_query;
template<bool Cosine>
using Op = std::conditional_t<Cosine, contracts::Cos, contracts::Sin>;

[[noreturn]] void uncertain(const char *operation, long long status) noexcept {
  std::fprintf(stderr, "Ascend trigonometric cannot safely release after %s: status=%lld\n", operation, status);
  std::terminate();
}
template<bool Cosine>
bool valid(const Context &c, const typename Op<Cosine>::Args &a) {
  first_query.check();
  if (c.device.type() != device || !c.stream || !c.acquire_workspace ||
      a.input.device() != c.device || a.out.device() != c.device ||
      a.input.dtype() != DataType::kFloat32 || a.out.dtype() != DataType::kFloat32 ||
      a.input.ndim() < 1 || a.input.ndim() > 8 || a.input.shape() != a.out.shape() ||
      !a.input.IsContiguous() || !a.out.IsContiguous()) return false;
  const auto maximum = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
  if (a.input.numel() > maximum) return false;
  if (!a.input.numel() || !a.input.data() || !a.out.data()) return true;
  const auto x = reinterpret_cast<std::uintptr_t>(a.input.data());
  const auto y = reinterpret_cast<std::uintptr_t>(a.out.data());
  const auto bytes = static_cast<std::size_t>(a.input.numel()) * sizeof(float);
  const auto end = std::numeric_limits<std::uintptr_t>::max();
  return x % alignof(float) == 0 && y % alignof(float) == 0 &&
         x <= end - bytes && y <= end - bytes && (x + bytes <= y || y + bytes <= x);
}

template<bool Cosine>
class Plan final : public sdk::Implementation<Op<Cosine>> {
  using Args = typename Op<Cosine>::Args;
  using Attrs = typename Op<Cosine>::Attrs;
  aclrtContext owner_ = nullptr;
  aclrtStream stream_;
  int ordinal_ = -1;
  TensorMetadata input_meta_, output_meta_;
  AclTensorCache input_, output_;
  aclOpExecutor *executor_ = nullptr;
  std::uint64_t bytes_ = 0;
  std::mutex mutex_;
  bool pending_ = false, failed_ = false;
public:
  Plan(const Context &c, const Args &a)
      : stream_(static_cast<aclrtStream>(c.stream)), input_meta_(a.input), output_meta_(a.out),
        input_(a.input), output_(a.out) {
    check(aclrtGetCurrentContext(&owner_), "trigonometric context");
    check(aclrtGetDevice(&ordinal_), "trigonometric device");
    if (!owner_ || ordinal_ < 0 || static_cast<std::size_t>(ordinal_) != c.device.index())
      throw std::invalid_argument("trigonometric requires its active device context");
  }
  ~Plan() override {
    aclrtContext caller = nullptr;
    const bool entered = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                         (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    if (!entered) {
      if (pending_) uncertain("lost owning context with submitted work", -1);
      input_.release(); output_.release();
      return;
    }
    if (pending_) {
      const auto drained = aclrtSynchronizeStream(stream_);
      if (drained != ACL_SUCCESS) uncertain("stream drain", drained);
    }
    if (executor_) {
      const auto destroyed = aclDestroyAclOpExecutor(executor_);
      if (destroyed != ACL_SUCCESS) uncertain("executor destruction", destroyed);
    }
    input_.destroy(); output_.destroy();
    if (caller != owner_) {
      const auto restored = aclrtSetCurrentContext(caller);
      if (restored != ACL_SUCCESS) uncertain("context restoration", restored);
    }
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &c, const Args &a, const Attrs &) override {
    std::lock_guard<std::mutex> lock(mutex_);
    aclrtContext current = nullptr; int ordinal = -1;
    if (failed_ || !valid<Cosine>(c, a) || c.stream != stream_ ||
        !(input_meta_ == TensorMetadata(a.input)) || !(output_meta_ == TensorMetadata(a.out)) ||
        aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner_ ||
        aclrtGetDevice(&ordinal) != ACL_SUCCESS || ordinal != ordinal_)
      throw std::invalid_argument("trigonometric plan context or arguments changed");
    if (!a.input.numel()) return;
    if (!a.input.data() || !a.out.data()) throw std::invalid_argument("trigonometric requires storage");
    try {
      auto *x = input_.get(executor_ ? const_cast<void *>(a.input.data()) : nullptr);
      auto *y = output_.get(executor_ ? const_cast<void *>(a.out.data()) : nullptr);
      if (!x || !y) throw std::runtime_error("trigonometric descriptor binding failed");
      if (!executor_) {
        auto guard = first_query.enter();
        aclOpExecutor *executor = nullptr;
        const auto result = Cosine ? aclnnCosGetWorkspaceSize(x, y, &bytes_, &executor)
                                   : aclnnSinGetWorkspaceSize(x, y, &bytes_, &executor);
        if (result != ACL_SUCCESS && executor)
          first_query.retire("trigonometric workspace query", result, input_, output_);
        check(result, "trigonometric workspace query");
        if (!executor) throw std::runtime_error("trigonometric query returned no executor");
        // Establish explicit ownership before workspace allocation can fail.
        const auto marked = aclSetAclOpExecutorRepeatable(executor);
        if (marked != ACL_SUCCESS)
          first_query.retire("trigonometric executor repeatability", marked, input_, output_);
        executor_ = executor;
        check(aclSetRawTensorAddr(x, const_cast<void *>(a.input.data())), "initialize trigonometric input");
        check(aclSetRawTensorAddr(y, const_cast<void *>(a.out.data())), "initialize trigonometric output");
      }
      check(aclSetInputTensorAddr(executor_, 0, x, const_cast<void *>(a.input.data())), "bind trigonometric input");
      check(aclSetOutputTensorAddr(executor_, 0, y, const_cast<void *>(a.out.data())), "bind trigonometric output");
      if (bytes_ > std::numeric_limits<std::size_t>::max()) throw std::overflow_error("trigonometric workspace overflow");
      auto workspace = bytes_ ? c.acquire_workspace(static_cast<std::size_t>(bytes_)) : WorkspaceLease{};
      if (bytes_ && (!workspace.data || workspace.size_in_bytes < bytes_ ||
          reinterpret_cast<std::uintptr_t>(workspace.data.get()) % 256))
        throw std::runtime_error("trigonometric requires aligned workspace");
      pending_ = true;
      check(Cosine ? aclnnCos(workspace.data.get(), bytes_, executor_, stream_)
                   : aclnnSin(workspace.data.get(), bytes_, executor_, stream_), "submit trigonometric");
      // Functional-first, as in the qualified SiLU provider. No device-wide drain.
      check(aclrtSynchronizeStream(stream_), "complete trigonometric invocation");
      pending_ = false;
    } catch (...) { failed_ = true; throw; }
  }
};
template<bool Cosine>
void add(sdk::Registry &r, const char *name) {
  using Contract = Op<Cosine>;
  const std::string id = std::string(name) + ":" + Contract::hash;
  r.add<Contract>({id, Contract::hash,
    [](const Context &c, const typename Contract::Args &a, const typename Contract::Attrs &) {
      return valid<Cosine>(c, a) ? Support::Yes() : Support::No("Ascend trigonometric requires disjoint contiguous FP32 rank1..8, stream and workspace allocator");
    },
    [](const Context &c, const typename Contract::Args &a, const typename Contract::Attrs &) {
      return std::make_unique<Plan<Cosine>>(c, a);
    }, device});
  r.set_default<Contract>(device, id);
}
struct ascend_aclnn_trigonometric final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_trigonometric::publish(sdk::Registry &r) { add<false>(r, "ascend.aclnn.sin"); add<true>(r, "ascend.aclnn.cos"); }
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_trigonometric)
