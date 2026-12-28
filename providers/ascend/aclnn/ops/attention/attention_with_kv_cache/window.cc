#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include "../../../common/view_copy.h"
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_softmax.h>
#include <algorithm>
#include <cmath>
#include <memory>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using ascend::aclnn::at_offset;
using ascend::aclnn::copy_bytes;
using ascend::aclnn::check;
using I = std::int64_t;

template<auto Query, auto Launch, class... A>
void submit(ascend::aclnn::EagerWorkspace &eager_, const Context &c, const char *label, A... args) {
  auto stream = static_cast<aclrtStream>(c.stream);
  std::uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  check(Query(args..., &bytes, &executor), label);
  if (!executor) throw std::runtime_error("missing attention executor");
  auto *workspace = eager_.get(c, bytes);
  check(Launch(workspace, bytes, executor, stream), label);
}

std::vector<std::int32_t> metadata(const Tensor &t) {
  std::vector<std::int32_t> data(t.numel());
  const auto bytes = data.size() * sizeof(std::int32_t);
  if (bytes) check(aclrtMemcpy(data.data(), bytes, t.data(), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
                   "read attention metadata");
  return data;
}

struct Window final : sdk::Implementation<contracts::FlashAttnWithKvcache> {
  ascend::aclnn::EagerWorkspace eager_;
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    int current = -1;
    if (c.device.type() != Device::Type::kAscend || !c.stream || !c.acquire_workspace ||
        aclrtGetDevice(&current) != ACL_SUCCESS || current != c.device.index() ||
        a.q.dtype() != DataType::kBFloat16 || !a.cache_seqlens || a.k || a.v ||
        a.rotary_cos || a.rotary_sin || a.cache_batch_idx || a.cache_leftpad ||
        a.alibi_slopes || a.softmax_lse || v.softcap || v.num_splits ||
        !a.q.IsContiguous() || !a.out.IsContiguous() || !a.k_cache.IsContiguous() ||
        !a.v_cache.IsContiguous() || !a.cache_seqlens->IsContiguous() ||
        (a.block_table && !a.block_table->IsContiguous()) ||
        a.q.size(3) > 256 || !a.q.size(3) || a.q.numel() > 1048576 ||
        !a.k_cache.size(1) || a.k_cache.size(1) > 128 ||
        (a.block_table && a.block_table->size(1) > 128 / a.k_cache.size(1)))
      return Support::No("Ascend short BF16 read-only cached attention requires dense storage and device lengths");
    return Support::Yes();
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    const auto stream = static_cast<aclrtStream>(c.stream);
    check(aclrtSynchronizeStream(stream), "wait for attention lengths and pages");
    const auto lengths = metadata(*a.cache_seqlens);
    const auto pages = a.block_table ? metadata(*a.block_table) : std::vector<std::int32_t>{};
    const I batch = a.q.size(0), rows = a.q.size(1), heads = a.q.size(2), d = a.q.size(3);
    const I block = a.k_cache.size(1), kv = a.k_cache.size(2);
    const I columns = a.block_table ? a.block_table->size(1) : 1;
    const I capacity = columns * block;
    for (auto n : lengths)
      if (n < 0 || n > capacity || (v.logical_kv_upper_bound && n > v.logical_kv_upper_bound))
        throw std::invalid_argument("invalid attention length");
    for (auto p : pages)
      if (p < 0 || std::size_t(p) >= a.k_cache.size(0))
        throw std::invalid_argument("invalid attention page");

    const std::size_t pitch = (capacity * d * sizeof(float) + 255) & ~std::size_t{255};
    WorkspaceLease lease = c.lease(10 * pitch);
    if (!lease.data || lease.size_in_bytes < 10 * pitch)
      throw std::runtime_error("insufficient cached attention workspace");
    auto slot = [&](I i) { return static_cast<char *>(lease.data.get()) + i * pitch; };
    I zero = 0, one = 1;
    using Axis = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
    Axis axis0(aclCreateIntArray(&zero, 1), aclDestroyIntArray);
    Axis axis1(aclCreateIntArray(&one, 1), aclDestroyIntArray);
    float scale = v.softmax_scale.value_or(1.0 / std::sqrt(double(d)));
    std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> factor(
        aclCreateScalar(&scale, ACL_FLOAT), aclDestroyScalar);
    if (!axis0 || !axis1 || !factor) throw std::runtime_error("invalid ACLNN attention metadata");

    for (I b = 0; b < batch; ++b) for (I r = 0; r < rows; ++r) {
      const I length = lengths[b], center = length - rows + r;
      const I first = v.window_size[0] < 0 ? 0 : std::max<I>(0, center - std::min<I>(v.window_size[0], capacity));
      const I right = v.causal ? 0 : v.window_size[1];
      const I end = right < 0 ? length : std::min<I>(length, center + std::min<I>(right, rows) + 1);
      const I n = end - first;
      const I row = (b * rows + r) * heads * d;
      if (n <= 0) {
        const auto bytes = heads * d * sizeof(std::uint16_t);
        check(aclrtMemsetAsync(at_offset(a.out, row), bytes, 0, bytes, stream), "zero masked attention");
        continue;
      }
      AclTensorCache q({1,d},ACL_BF16,nullptr), out({1,d},ACL_BF16,nullptr),
          k({n,d},ACL_BF16,nullptr), value({n,d},ACL_BF16,nullptr),
          qf({1,d},ACL_FLOAT,nullptr), kf({n,d},ACL_FLOAT,nullptr), vf({n,d},ACL_FLOAT,nullptr),
          product({n,d},ACL_FLOAT,nullptr), scores({n,1},ACL_FLOAT,nullptr),
          scaled({n,1},ACL_FLOAT,nullptr), prob({n,1},ACL_FLOAT,nullptr), sum({1,d},ACL_FLOAT,nullptr);
      for (I h = 0; h < heads; ++h) {
        const I offset = row + h * d;
        if (h % (heads / kv) == 0) {
          for (I j = first; j < end; ++j) {
            const I page = a.block_table ? pages[b * columns + j / block] : b;
            const I source = ((page * block + j % block) * kv + h / (heads / kv)) * d;
            const I bytes = d * sizeof(std::uint16_t);
            copy_bytes(c, slot(0) + (j-first)*bytes, at_offset(a.k_cache, source), bytes);
            copy_bytes(c, slot(1) + (j-first)*bytes, at_offset(a.v_cache, source), bytes);
          }
          submit<aclnnCastGetWorkspaceSize,aclnnCast>(eager_,c,"cast K",k.get(slot(0)),ACL_FLOAT,kf.get(slot(2)));
          submit<aclnnCastGetWorkspaceSize,aclnnCast>(eager_,c,"cast V",value.get(slot(1)),ACL_FLOAT,vf.get(slot(3)));
        }
        submit<aclnnCastGetWorkspaceSize,aclnnCast>(eager_,c,"cast Q",q.get(at_offset(a.q,offset)),ACL_FLOAT,qf.get(slot(4)));
        submit<aclnnMulGetWorkspaceSize,aclnnMul>(eager_,c,"QK",qf.get(slot(4)),kf.get(slot(2)),product.get(slot(5)));
        submit<aclnnReduceSumGetWorkspaceSize,aclnnReduceSum>(eager_,c,"dot",product.get(slot(5)),axis1.get(),true,ACL_FLOAT,scores.get(slot(6)));
        submit<aclnnMulsGetWorkspaceSize,aclnnMuls>(eager_,c,"scale",scores.get(slot(6)),factor.get(),scaled.get(slot(7)));
        submit<aclnnSoftmaxGetWorkspaceSize,aclnnSoftmax>(eager_,c,"softmax",scaled.get(slot(7)),zero,prob.get(slot(8)));
        submit<aclnnMulGetWorkspaceSize,aclnnMul>(eager_,c,"weighted V",prob.get(slot(8)),vf.get(slot(3)),product.get(slot(5)));
        submit<aclnnReduceSumGetWorkspaceSize,aclnnReduceSum>(eager_,c,"attention sum",product.get(slot(5)),axis0.get(),true,ACL_FLOAT,sum.get(slot(9)));
        submit<aclnnCastGetWorkspaceSize,aclnnCast>(eager_,c,"attention output",sum.get(slot(9)),ACL_BF16,out.get(at_offset(a.out,offset)));
      }
    }
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Window)
