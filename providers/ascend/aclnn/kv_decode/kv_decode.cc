#include <infini/ops/contracts/attention_paged_decode_cpu_control.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>

#include "../../common/stream_binding.h"
#include "../common/first_query_guard.h"
#include "../common/status.h"
#include <aclnnop/aclnn_incre_flash_attention_v4.h>

#include <algorithm>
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
  const auto type = t.dtype() == DataType::kFloat16 ? ACL_FLOAT16 : ACL_BF16;
  Desc d(aclCreateTensor(shape, 3, type, stride, 0, ACL_FORMAT_ND, shape, 3, data),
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
    const auto d = a.q.size(3);
    if (!eligible(c, a.q) || !eligible(c, a.k_cache) || !eligible(c, a.v_cache) ||
        !eligible(c, a.out) || !eager(c))
      return Support::No("ACLNN KV needs dense storage and a local eager stream");
    const double scale = at.softmax_scale.value_or(1. / std::sqrt(double(d)));
    if (!std::isfinite(float(scale)) || float(scale) <= 0)
      return Support::No("ACLNN KV requires a positive finite scale");
    if constexpr (!host) {
      if (a.k || a.v || a.rotary_cos || a.rotary_sin || a.cache_batch_idx || a.cache_leftpad ||
          a.alibi_slopes || a.softmax_lse || at.softcap != 0 || at.num_splits ||
          (a.cache_seqlens && !eligible(c, *a.cache_seqlens)))
        return Support::No("ACLNN KV requires read-only caches and dense lengths");
      if (!a.block_table) {
        if ((a.q.dtype() != DataType::kFloat16 && a.q.dtype() != DataType::kBFloat16) ||
            a.q.size(0) > 8 || a.q.size(0) != a.k_cache.size(0) || a.q.size(1) > 8 ||
            h > 40 || kv > 8 || page > 256 || (d != 32 && d != 64 && d != 128))
          return Support::No("ACLNN KV dense mode needs short FP16 or BF16 rows");
        return Support::Yes();
      }
      if (!a.cache_seqlens || at.window_size[0] != -1 || at.window_size[1] != -1 ||
          !eligible(c, *a.block_table) || a.block_table->size(1) > (page == 256 ? 2u : 1u))
        return Support::No("ACLNN KV paged mode requires full window and dense indices");
    }
    if (a.q.size(0) != 1 || a.q.size(1) != 1)
      return Support::No("ACLNN KV paged mode needs a single token");
    if constexpr (host) {
      // Only the host contract allows checking the length before submission.
      const auto *n = static_cast<const int32_t *>(a.cache_seqlens.data());
      if (a.block_table.size(1) != 1 && (!n || *n > int64_t(page)))
        return Support::No("ACLNN host KV needs a single logical page");
      if (a.q.dtype() == DataType::kFloat32 && h == kv && n && *n == 1)
        return Support::Yes();
    }
    const bool grouped = (h == 16 || h == 32 || h == 40) && kv == 8 &&
                         (page == 256 || (host && page == 64));
    const bool small = h == 2 && kv == 1 && page == 16;
    if (a.q.dtype() != DataType::kBFloat16 || d != 128 || (!grouped && !small))
      return Support::No("ACLNN paged KV needs qualified BF16 D128 rows");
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
      if (!a.block_table) {
        dense(c, a, at);
        return;
      }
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
    submit(c, a, at, length, 0, std::size_t(ids[0]) * page, length > page, columns);
  }

private:
  // A bottom-right aligned causal/local mask is a contiguous interval
  // per query row. Validate all lengths before writing any output.
  static void dense(const Context &c, const Args &a, const Attrs &at) {
    const int64_t capacity = a.k_cache.size(1), batch = a.q.size(0), queries = a.q.size(1);
    int32_t lengths[8]{};
    std::fill_n(lengths, batch, capacity);
    if (a.cache_seqlens) {
      check(aclrtMemcpyAsync(lengths, sizeof(lengths), a.cache_seqlens->data(),
                             batch * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, c.stream),
            "read dense KV lengths");
      check(aclrtSynchronizeStream(c.stream), "wait for dense KV lengths");
    }
    for (int b = 0; b < batch; ++b)
      if (lengths[b] < 0 || lengths[b] > capacity ||
          (at.logical_kv_upper_bound && lengths[b] > at.logical_kv_upper_bound))
        throw std::invalid_argument("invalid dense KV length");
    const auto left = std::min(at.window_size[0], capacity + queries);
    const auto right = at.causal ? 0 : std::min(at.window_size[1], capacity + queries);
    for (int b = 0; b < batch; ++b) {
      const int64_t end = lengths[b];
      for (int t = 0; t < queries; ++t) {
        const auto anchor = end - queries + t;
        const auto lo = left < 0 ? 0 : std::max<int64_t>(0, anchor - left);
        const auto hi = right < 0 ? end : std::min(end, anchor + right + 1);
        submit(c, a, at, std::max<int64_t>(0, hi - lo), b * queries + t, b * capacity + lo);
      }
    }
  }

  static void submit(const Context &c, const Args &a, const Attrs &at, int64_t length,
                     std::size_t row, std::size_t start, bool paged = false, int64_t columns = 1) {
    const auto bytes_per_row = a.q.size(2) * a.q.size(3) * a.q.element_size();
    const auto offset = row * bytes_per_row;
    auto *dst = static_cast<char *>(const_cast<void *>(a.out.data())) + offset;
    if (!length) {
      check(aclrtMemsetAsync(dst, bytes_per_row, 0, bytes_per_row, c.stream), "zero empty KV row");
      return;
    }
    const auto pos = start * a.v_cache.size(2) * a.v_cache.size(3) * a.v_cache.element_size();
    if constexpr (host) {
      // With one key and equal head counts every head selects its V exactly.
      if (a.q.dtype() == DataType::kFloat32) {
        if (length != 1) throw std::invalid_argument("expected one KV token");
        const auto *src = static_cast<const char *>(a.v_cache.data()) + pos;
        check(aclrtMemcpyAsync(dst, bytes_per_row, src, bytes_per_row,
                               ACL_MEMCPY_DEVICE_TO_DEVICE, c.stream), "copy single KV value");
        return;
      }
    }
    // A physical prefix is already contiguous BSH. Expose only live
    // tokens to V4 without copying KV or uploading a host page ID.
    const int64_t page = a.k_cache.size(1);
    auto cache = [&](const Tensor &t) {
      if (paged) return as_list(bsh(t, t.size(0), page));
      return as_list(bsh(t, 1, length, pos));
    };
    const int64_t n = length;
    Invocation live{bsh(a.q, 1, 1, offset), bsh(a.out, 1, 1, offset), {nullptr, aclDestroyTensor},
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
        a.q.size(2), at.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(3)))), layout, a.k_cache.size(2),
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
