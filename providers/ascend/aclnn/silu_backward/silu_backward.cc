#include "../../../common/copy/strided_unary.h"
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/silu_backward.h>
#include "../common/launch.h"
#include "../common/first_query_guard.h"
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_silu.h>
#include <aclnnop/aclnn_silu_backward.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
ascend::aclnn::FirstQueryGuard first_query;
[[noreturn]] void uncertain(const char *operation, long long status) noexcept {
  std::fprintf(stderr, "Ascend SiLU cannot safely release after %s: status=%lld\n", operation, status);
  std::terminate();
}
template<bool Backward>
using Op = std::conditional_t<Backward, contracts::SiluBackward, contracts::Silu>;
template<bool Backward>
const Tensor &output(const typename Op<Backward>::Args &a) {
  if constexpr (Backward) return a.grad_input;
  else return a.out;
}
bool disjoint(const Tensor &a, const Tensor &b, std::size_t bytes) {
  if (!bytes || !a.data() || !b.data()) return true;
  const auto x = reinterpret_cast<std::uintptr_t>(a.data());
  const auto y = reinterpret_cast<std::uintptr_t>(b.data());
  const auto maximum = std::numeric_limits<std::uintptr_t>::max();
  return x <= maximum - bytes && y <= maximum - bytes && (x + bytes <= y || y + bytes <= x);
}
template<bool Backward>
bool valid(const Context &c, const typename Op<Backward>::Args &a) {
  first_query.check();
  const auto &x = a.input, &y = output<Backward>(a);
  const auto dtype = x.dtype();
  if (c.device.type() != device || !c.stream || !c.acquire_workspace ||
      x.ndim() < 1 || x.ndim() > 8 || x.device() != c.device || y.device() != c.device ||
      (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      y.dtype() != dtype || x.shape() != y.shape() || !x.IsContiguous() || !y.IsContiguous()) return false;
  const auto maximum = (std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / 3 - 255) / sizeof(float);
  bool empty = false;
  for (std::size_t i = 0; i < x.ndim(); ++i) {
    if (x.size(i) > std::size_t(std::numeric_limits<std::int64_t>::max())) return false;
    empty = empty || x.size(i) == 0;
  }
  std::size_t count = empty ? 0 : 1;
  if (!empty) for (std::size_t i = 0; i < x.ndim(); ++i) {
    if (x.size(i) > maximum / count) return false;
    count *= x.size(i);
  }
  if (x.numel() != count) return false;
  const auto element = dtype == DataType::kFloat32 ? 4u : 2u;
  const auto aligned = [&](const Tensor &t) {
    return !t.data() || reinterpret_cast<std::uintptr_t>(t.data()) % element == 0;
  };
  if (!aligned(x) || !aligned(y) || !disjoint(x, y, count * element)) return false;
  if constexpr (Backward) {
    const auto &g = a.grad_output;
    if (g.device() != c.device || g.dtype() != dtype || g.shape() != x.shape() ||
        !g.IsContiguous() || !aligned(g) || !disjoint(g, y, count * element)) return false;
  }
  return true;
}

enum class Kind { Cast, Forward, Backward };
struct Stage {
  aclOpExecutor *executor = nullptr;
  std::uint64_t bytes = 0;
  Kind kind = Kind::Forward;
  aclDataType cast_type = ACL_FLOAT;
  std::array<aclTensor *, 2> inputs{};
  aclTensor *out = nullptr;
};
template<bool Backward>
class Plan final : public sdk::Implementation<Op<Backward>> {
  using Args = typename Op<Backward>::Args;
  using Attrs = typename Op<Backward>::Attrs;
  aclrtContext owner_ = nullptr;
  aclrtStream stream_;
  int ordinal_ = -1;
  TensorMetadata x_meta_, y_meta_;
  std::optional<TensorMetadata> g_meta_;
  AclTensorCache x_, y_, g_, px_, py_, pg_;
  std::array<Stage, 4> stages_{};
  std::mutex mutex_;
  bool pending_ = false, failed_ = false;
  void release_descriptors(bool destroy) noexcept {
    for (auto *d : {&x_, &y_, &g_, &px_, &py_, &pg_}) {
      if (destroy) d->destroy();
      else d->release();
    }
  }
  aclTensor *bind(AclTensorCache &descriptor, void *address) {
    auto *value = descriptor.get(address);
    if (!value) throw std::runtime_error("SiLU could not bind a tensor descriptor");
    return value;
  }
  void submit(std::size_t index, const Context &c, Kind kind, aclDataType cast_type,
              std::array<aclTensor *, 2> inputs, std::array<void *, 2> addresses,
              aclTensor *out, void *out_address) {
    // CANN does not promise repeatability for Cast. Each promoted chain
    // binds its actual temporary addresses and consumes one-shot executors.
    // The direct FP32 path retains its prepared executor.
    if (kind == Kind::Cast || index != 0) {
      std::uint64_t bytes = 0;
      aclOpExecutor *op = nullptr;
      aclnnStatus result;
      if (kind == Kind::Cast)
        result = aclnnCastGetWorkspaceSize(inputs[0], cast_type, out, &bytes, &op);
      else if (kind == Kind::Backward)
        result = aclnnSiluBackwardGetWorkspaceSize(inputs[0], inputs[1], out, &bytes, &op);
      else
        result = aclnnSiluGetWorkspaceSize(inputs[0], out, &bytes, &op);
      check(result, "query promoted SiLU stage");
      if (!op) throw std::runtime_error("missing promoted SiLU executor");
      auto &workspace = GetWorkspacePool().Ensure(stream_, bytes);
      pending_ = true;
      if (kind == Kind::Cast) check(aclnnCast(workspace.buf, bytes, op, stream_), "cast SiLU operands");
      else if (kind == Kind::Backward) check(aclnnSiluBackward(workspace.buf, bytes, op, stream_), "promoted SiLU backward");
      else check(aclnnSilu(workspace.buf, bytes, op, stream_), "promoted SiLU forward");
      return;
    }
    auto &s = stages_.at(index);
    if (!s.executor) {
      // A later stage already has work in flight. Keep its original fail-stop policy.
      auto guard = pending_ ? std::unique_lock<std::mutex>{} : first_query.enter();
      const auto ambiguous = [&](const char *operation, long long status) {
        if (pending_) uncertain(operation, status);
        if (kind == Kind::Backward) first_query.retire(operation, status, x_, y_, g_);
        first_query.retire(operation, status, x_, y_);
      };
      aclOpExecutor *executor = nullptr;
      aclnnStatus result;
      if (kind == Kind::Backward)
        result = aclnnSiluBackwardGetWorkspaceSize(inputs[0], inputs[1], out, &s.bytes, &executor);
      else result = aclnnSiluGetWorkspaceSize(inputs[0], out, &s.bytes, &executor);
      if (result != ACL_SUCCESS && executor) ambiguous("SiLU workspace query", result);
      check(result, "SiLU workspace query");
      if (!executor) throw std::runtime_error("SiLU query returned no executor");
      // Mark before consumer allocation can throw. Uncertain ownership after
      // a failed transition cannot be repaired by guessing or resubmission.
      const auto marked = aclSetAclOpExecutorRepeatable(executor);
      if (marked != ACL_SUCCESS) ambiguous("SiLU executor repeatability", marked);
      s.executor = executor; s.kind = kind; s.cast_type = cast_type;
      s.inputs = inputs; s.out = out;
      if (!pending_) {
        check(aclSetRawTensorAddr(inputs[0], addresses[0]), "initialize SiLU input");
        if (kind == Kind::Backward)
          check(aclSetRawTensorAddr(inputs[1], addresses[1]), "initialize SiLU source");
        check(aclSetRawTensorAddr(out, out_address), "initialize SiLU output");
      }
    }
    if (s.kind != kind || s.cast_type != cast_type || s.inputs != inputs || s.out != out)
      throw std::invalid_argument("SiLU stage metadata changed");
    check(aclSetInputTensorAddr(s.executor, 0, s.inputs[0], addresses[0]), "bind SiLU input");
    if (kind == Kind::Backward)
      check(aclSetInputTensorAddr(s.executor, 1, s.inputs[1], addresses[1]), "bind SiLU source");
    check(aclSetOutputTensorAddr(s.executor, 0, s.out, out_address), "bind SiLU output");
    if (s.bytes > std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("SiLU workspace size overflow");
    auto workspace = s.bytes ? c.acquire_workspace(static_cast<std::size_t>(s.bytes)) : WorkspaceLease{};
    if (s.bytes && (!workspace.data || workspace.size_in_bytes < s.bytes ||
        reinterpret_cast<std::uintptr_t>(workspace.data.get()) % 256))
      throw std::runtime_error("SiLU requires aligned workspace");
    pending_ = true;
    if (kind == Kind::Backward) check(aclnnSiluBackward(workspace.data.get(), s.bytes, s.executor, stream_), "submit SiLU backward");
    else check(aclnnSilu(workspace.data.get(), s.bytes, s.executor, stream_), "submit SiLU forward");
  }
public:
  Plan(const Context &c, const Args &a)
      : stream_(static_cast<aclrtStream>(c.stream)), x_meta_(a.input), y_meta_(output<Backward>(a)),
        x_(a.input), y_(output<Backward>(a)) {
    check(aclrtGetCurrentContext(&owner_), "SiLU context");
    check(aclrtGetDevice(&ordinal_), "SiLU device");
    if (!owner_ || ordinal_ < 0 || static_cast<std::size_t>(ordinal_) != c.device.index())
      throw std::invalid_argument("SiLU requires its active device context");
    if constexpr (Backward) { g_meta_.emplace(a.grad_output); g_ = AclTensorCache(a.grad_output); }
    if (a.input.dtype() != DataType::kFloat32 && a.input.numel()) {
      std::vector<std::int64_t> shape(a.input.shape().begin(), a.input.shape().end());
      px_ = AclTensorCache(shape, ACL_FLOAT, nullptr);
      py_ = AclTensorCache(shape, ACL_FLOAT, nullptr);
      if constexpr (Backward) pg_ = AclTensorCache(shape, ACL_FLOAT, nullptr);
    }
  }
  ~Plan() override {
    aclrtContext caller = nullptr;
    const bool entered = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                         (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    if (!entered) {
      if (pending_) uncertain("lost owning context with submitted work", -1);
      release_descriptors(false);
      return;
    }
    if (pending_) {
      const auto drained = aclrtSynchronizeStream(stream_);
      if (drained != ACL_SUCCESS) uncertain("stream drain", drained);
    }
    for (auto &s : stages_) if (s.executor) {
      const auto destroyed = aclDestroyAclOpExecutor(s.executor);
      if (destroyed != ACL_SUCCESS) uncertain("executor destruction", destroyed);
    }
    release_descriptors(true);
    if (caller != owner_) {
      const auto restored = aclrtSetCurrentContext(caller);
      if (restored != ACL_SUCCESS) uncertain("context restoration", restored);
    }
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &c, const Args &a, const Attrs &) override {
    std::lock_guard<std::mutex> lock(mutex_);
    aclrtContext current = nullptr; int ordinal = -1;
    if (failed_ || !valid<Backward>(c, a) || !(x_meta_ == TensorMetadata(a.input)) ||
        !(y_meta_ == TensorMetadata(output<Backward>(a))) || c.stream != stream_ ||
        aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner_ ||
        aclrtGetDevice(&ordinal) != ACL_SUCCESS || ordinal != ordinal_)
      throw std::invalid_argument("SiLU plan context or arguments changed");
    if constexpr (Backward) if (!(*g_meta_ == TensorMetadata(a.grad_output)))
      throw std::invalid_argument("SiLU gradient metadata changed");
    if (!a.input.numel()) return;
    auto *xp = const_cast<void *>(a.input.data()), *yp = const_cast<void *>(output<Backward>(a).data());
    if (!xp || !yp) throw std::invalid_argument("SiLU requires data addresses");
    try {
      // Keep user and workspace addresses out of an unowned first executor.
      const bool first = !stages_[0].executor;
      const bool direct = a.input.dtype() == DataType::kFloat32;
      auto *x = bind(x_, first && direct ? nullptr : xp), *y = bind(y_, first && direct ? nullptr : yp);
      void *gp = nullptr; aclTensor *g = nullptr;
      if constexpr (Backward) {
        gp = const_cast<void *>(a.grad_output.data());
        if (!gp) throw std::invalid_argument("SiLU requires a gradient address");
        g = bind(g_, first && direct ? nullptr : gp);
      }
      if (a.input.dtype() == DataType::kFloat32) {
        if constexpr (Backward) submit(0, c, Kind::Backward, ACL_FLOAT, {g, x}, {gp, xp}, y, yp);
        else submit(0, c, Kind::Forward, ACL_FLOAT, {x, nullptr}, {xp, nullptr}, y, yp);
      } else {
        const auto bytes = static_cast<std::size_t>(a.input.numel()) * sizeof(float);
        const auto stride = (bytes + 255) & ~std::size_t(255);
        const auto size = stride * (Backward ? 3 : 2);
        auto staging = c.acquire_workspace(size);
        if (!staging.data || staging.size_in_bytes < size ||
            reinterpret_cast<std::uintptr_t>(staging.data.get()) % 256)
          throw std::runtime_error("SiLU requires aligned FP32 staging");
        auto *base = static_cast<char *>(staging.data.get());
        void *fp_x = base, *fp_y = base + stride, *fp_g = base + 2 * stride;
        auto *px = bind(px_, fp_x), *py = bind(py_, fp_y);
        std::size_t index = 0;
        submit(index++, c, Kind::Cast, ACL_FLOAT, {x, nullptr}, {xp, nullptr}, px, fp_x);
        if constexpr (Backward) {
          auto *pg = bind(pg_, fp_g);
          submit(index++, c, Kind::Cast, ACL_FLOAT, {g, nullptr}, {gp, nullptr}, pg, fp_g);
          submit(index++, c, Kind::Backward, ACL_FLOAT, {pg, px}, {fp_g, fp_x}, py, fp_y);
        } else submit(index++, c, Kind::Forward, ACL_FLOAT, {px, nullptr}, {fp_x, nullptr}, py, fp_y);
        const auto target = a.input.dtype() == DataType::kFloat16 ? ACL_FLOAT16 : ACL_BF16;
        submit(index, c, Kind::Cast, target, {py, nullptr}, {fp_y, nullptr}, y, yp);
      }
      // Functional first: serialize state reuse until async descriptor rebinding
      // has its own qualification. This drains only the owning queue.
      check(aclrtSynchronizeStream(stream_), "complete SiLU invocation");
      pending_ = false;
    } catch (...) { failed_ = true; throw; }
  }
};
template<bool Backward>
void add(sdk::Registry &r, const char *name) {
  using Contract = Op<Backward>;
  const std::string id = std::string(name) + ":" + Contract::hash;
  r.add<Contract>({id, Contract::hash,
    [](const Context &c, const typename Contract::Args &a, const typename Contract::Attrs &) {
      return valid<Backward>(c, a) ? Support::Yes() : Support::No("Ascend SiLU requires contiguous disjoint FP32/FP16/BF16 tensors, explicit stream and stream-ordered workspace allocator");
    },
    [](const Context &c, const typename Contract::Args &a, const typename Contract::Attrs &) {
      return std::make_unique<Plan<Backward>>(c, a);
    }, device});
  r.set_default<Contract>(device, id);
}
struct ascend_aclnn_silu_backward final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_silu_backward::publish(sdk::Registry &r) {
  movement::register_strided<contracts::Silu, Plan<false>>(r, device, "ascend.aclnn.views.");
  add<false>(r, "ascend.aclnn.silu");
  add<true>(r, "ascend.aclnn.silu_backward");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_silu_backward)
