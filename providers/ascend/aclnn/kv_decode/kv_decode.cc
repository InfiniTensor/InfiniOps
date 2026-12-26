#include <infini/ops/contracts/attention_paged_decode_cpu_control.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>

#include "../../common/stream_binding.h"
#include "../common/first_query_guard.h"
#include "../common/status.h"
#include <aclnnop/aclnn_incre_flash_attention_v4.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using DeviceKV = contracts::FlashAttnWithKvcache;
using HostKV = contracts::FlashPagedDecodeCpuControl;
using Binding = ascend::cann91::Binding;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
constexpr std::size_t workspace = 20u << 20;
ascend::aclnn::FirstQueryGuard guard;

bool eligible(const Context &c, const Tensor &t) {
  if (t.device() != c.device || !t.IsContiguous() || t.numel() > INT32_MAX) return false;
  if (!c.workspace || !t.data()) return true;
  const auto p = reinterpret_cast<uintptr_t>(t.data());
  const auto w = reinterpret_cast<uintptr_t>(c.workspace);
  return w <= UINTPTR_MAX - workspace && w % 256 == 0 &&
         (p >= w + workspace || (p <= w && t.numel() * t.element_size() <= w - p));
}

bool eager(const Context &c) {
  uint32_t state = 0;
  aclmdlRICaptureStatus capture{};
  aclmdlRI graph = nullptr;
  return Binding::current(c).owner &&
         aclrtGetStreamOverflowSwitch(c.stream, &state) == ACL_SUCCESS &&
         aclmdlRICaptureGetInfo(c.stream, &capture, &graph) == ACL_SUCCESS &&
         capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
}

using Desc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using List = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;
using Length = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

Desc bsh(const Tensor &t, int64_t batch, int64_t seq, std::size_t offset = 0) {
  const int64_t width = t.size(2) * t.size(3);
  const int64_t shape[] = {batch, seq, width}, stride[] = {seq * width, width, 1};
  auto *data = static_cast<char *>(const_cast<void *>(t.data())) + offset;
  Desc d(aclCreateTensor(shape, 3, ACL_BF16, stride, 0, ACL_FORMAT_ND, shape, 3, data),
         aclDestroyTensor);
  if (!d) throw std::runtime_error("KV BSH descriptor creation failed");
  return d;
}

List as_list(Desc tensor) {
  const aclTensor *items[] = {tensor.get()};
  List result(aclCreateTensorList(items, 1), aclDestroyTensorList);
  if (!result) throw std::runtime_error("KV tensor list creation failed");
  tensor.release(); // The list owns its element.
  return result;
}

struct Invocation {
  Desc q, out, table;
  List k, v;
  Length length;

  void release() {
    q.release();
    out.release();
    table.release();
    k.release();
    v.release();
    length.release();
  }
};

template<class Op>
class Decode final : public sdk::Implementation<Op> {
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;
  static constexpr bool host = std::is_same_v<Op, HostKV>;
  const aclrtContext owner_;

public:
  explicit Decode(const Context &ctx) : owner_(Binding::require(ctx).owner) {}

  static Support supports(const Context &c, const Args &a, const Attrs &at) {
    guard.check();
    const auto h = a.q.size(2), kv = a.k_cache.size(2), page = a.k_cache.size(1);
    const bool grouped = (h == 16 || h == 32 || h == 40) && kv == 8 && page == 256;
    const bool small = h == 2 && kv == 1 && page == 16;
    if (a.q.dtype() != DataType::kBFloat16 || a.q.size(0) != 1 || a.q.size(1) != 1 ||
        a.q.size(3) != 128 || (!grouped && !small) ||
        !eligible(c, a.q) || !eligible(c, a.k_cache) || !eligible(c, a.v_cache) ||
        !eligible(c, a.out) || !eager(c))
      return Support::No("ACLNN KV needs qualified B=1 BF16 D128 rows, dense storage and local eager stream");
    const double scale = at.softmax_scale.value_or(1. / std::sqrt(128.));
    if (!std::isfinite(float(scale)) || float(scale) <= 0)
      return Support::No("ACLNN KV requires a positive finite scale");
    if constexpr (host) {
      // A wider table may have unused columns. Only host controls may
      // be inspected here, and a later crossing must fail pre-submission.
      if (a.block_table.size(1) != 1 && (!a.cache_seqlens.data() ||
          *static_cast<const int32_t *>(a.cache_seqlens.data()) > int64_t(page)))
        return Support::No("ACLNN host KV needs a single logical page");
    } else {
      if (!a.cache_seqlens || !a.block_table || a.k || a.v || a.rotary_cos || a.rotary_sin ||
          a.cache_batch_idx || a.cache_leftpad || a.alibi_slopes || a.softmax_lse ||
          at.window_size[0] != -1 || at.window_size[1] != -1 || at.softcap != 0 || at.num_splits ||
          !eligible(c, *a.cache_seqlens) || !eligible(c, *a.block_table) ||
          a.block_table->size(1) > (small ? 1u : 2u))
        return Support::No("ACLNN KV requires read-only full-window paged decode and dense indices");
    }
    return Support::Yes();
  }

  Support binding_support(const Context &c) const override {
    return Binding::current(c).owner == owner_ ? Support::Yes()
        : Support::No("ACLNN KV requires its original ACL context");
  }

  std::size_t workspace_size_in_bytes() const override { return workspace; }

  void execute(const Context &c, const Args &a, const Attrs &at) override {
    const int64_t page = a.k_cache.size(1);
    int32_t length = 0, ids[2]{};
    int64_t columns = 1;
    if constexpr (host) {
      // Already validated by the host-control rule on each rebind.
      length = *static_cast<const int32_t *>(a.cache_seqlens.data());
      ids[0] = *static_cast<const int32_t *>(a.block_table.data());
    } else {
      columns = a.block_table->size(1);
      check(aclrtMemcpyAsync(&length, sizeof(length), a.cache_seqlens->data(), sizeof(length),
                             ACL_MEMCPY_DEVICE_TO_HOST, c.stream), "read KV length");
      const auto copied = aclrtMemcpyAsync(ids, sizeof(ids), a.block_table->data(),
                                           columns * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, c.stream);
      const auto drained = aclrtSynchronizeStream(c.stream);
      check(copied, "read KV pages");
      check(drained, "wait for KV metadata");
    }
    if (length < 0 || length > columns * page ||
        (at.logical_kv_upper_bound && length > at.logical_kv_upper_bound))
      throw std::invalid_argument("KV length outside logical bound");
    for (int i = 0; i * page < length; ++i)
      if (ids[i] < 0 || std::size_t(ids[i]) >= a.k_cache.size(0))
        throw std::invalid_argument("invalid KV page");
    if (!length) {
      const auto bytes = a.out.numel() * a.out.element_size();
      check(aclrtMemsetAsync(const_cast<void *>(a.out.data()), bytes, 0, bytes, c.stream), "zero empty KV row");
      return;
    }

    // A single physical prefix is already contiguous BSH. Expose only
    // live tokens to V4, without copying KV or uploading a host page ID.
    const bool paged = length > page;
    auto cache = [&](const Tensor &t) {
      if (paged) return as_list(bsh(t, t.size(0), page));
      const auto offset = std::size_t(ids[0]) * page * t.size(2) * t.size(3) * t.element_size();
      return as_list(bsh(t, 1, length, offset));
    };
    const int64_t n = length;
    Invocation live{bsh(a.q, 1, 1), bsh(a.out, 1, 1), {nullptr, aclDestroyTensor},
                    cache(a.k_cache), cache(a.v_cache), {aclCreateIntArray(&n, 1), aclDestroyIntArray}};
    if (!live.length) throw std::runtime_error("KV length descriptor creation failed");
    if constexpr (!host) {
      if (paged) {
        const int64_t shape[] = {1, columns}, stride[] = {columns, 1};
        live.table.reset(aclCreateTensor(shape, 2, ACL_INT32, stride, 0, ACL_FORMAT_ND,
                                         shape, 2, const_cast<void *>(a.block_table->data())));
        if (!live.table) throw std::runtime_error("KV table descriptor creation failed");
      }
    }
    char layout[] = "BSH";
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto lock = guard.enter();
    const auto rc = aclnnIncreFlashAttentionV4GetWorkspaceSize(
        live.q.get(), live.k.get(), live.v.get(), nullptr, nullptr, live.length.get(),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, live.table.get(), nullptr,
        a.q.size(2), at.softmax_scale.value_or(1. / std::sqrt(128.)), layout, a.k_cache.size(2),
        paged ? page : 0, 0, live.out.get(), &bytes, &executor);
    if (rc && executor) guard.retire("KV V4 workspace query", rc, live);
    check(rc, "KV V4 workspace query");
    if (!executor) throw std::runtime_error("missing KV V4 executor");
    if (bytes > workspace) guard.retire_prepared("KV V4 workspace exceeds reservation", live);
    const auto status = aclnnIncreFlashAttentionV4(c.workspace, bytes, executor, c.stream);
    if (status) guard.retire_submission("KV V4", status, live);
  }
};

template<class Op>
void install(sdk::Registry &registry, const char *id) {
  registry.add_variant<Op>({id, Op::hash, Decode<Op>::supports,
      [](const Context &ctx, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Decode<Op>>(ctx);
      }, device});
#ifdef INFINIOPS_KV_DECODE_DEFAULT
  registry.set_default<Op>(device, id);
#endif
}

struct ascend_aclnn_kv_decode final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_kv_decode::publish(sdk::Registry &registry) {
  install<DeviceKV>(registry, "ascend.aclnn.kv_decode");
  install<HostKV>(registry, "ascend.aclnn.kv_decode_host");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_kv_decode)
