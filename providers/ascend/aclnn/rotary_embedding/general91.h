#pragma once
#include <infini/ops/contracts/rotary_embedding.h>
#include "../common/status.h"
#include "../common/workspace_pool_pinned.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_copy.h>
#include <aclnnop/aclnn_index_select.h>
#include <aclnnop/aclnn_mul.h>
#include <memory>

namespace infini::ops::ascend::rope {
using aclnn::check;
using Contract = contracts::RotaryEmbedding;

inline Support supports(const Contract::Args &a) {
  if (!a.positions.IsContiguous() || !a.query.IsContiguous() ||
      (a.key && !a.key->IsContiguous()) || !a.cos_sin_cache.IsContiguous())
    return Support::No("Ascend ACLNN RoPE requires contiguous positions, heads and cache");
  // The query contains at least as many heads as the key. Its element count
  // bounds each compact FP32 lane and the gathered cache.
  constexpr auto limit = std::size_t(std::numeric_limits<std::int32_t>::max());
  if (a.query.numel() > limit || a.cos_sin_cache.numel() > limit)
    return Support::No("Ascend ACLNN RoPE exceeds the device indexing domain");
  return Support::Yes();
}

inline aclDataType dtype(const Tensor &t) {
  if (t.dtype() == DataType::kFloat32) return ACL_FLOAT;
  if (t.dtype() == DataType::kFloat16) return ACL_FLOAT16;
  if (t.dtype() == DataType::kBFloat16) return ACL_BF16;
  throw std::invalid_argument("unsupported RoPE dtype");
}

// ACLNN operations share one stream. Keep every view alive until completion.
// The input position range check runs in the caller before any in-place write.
class Rotation {
  using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
  using Dims = std::vector<std::int64_t>;
  std::vector<Descriptor> views_;
  aclrtStream stream_;
  float plus_ = 1, minus_ = -1;
  using Scalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;
  Scalar plus{aclCreateScalar(&plus_, ACL_FLOAT), aclDestroyScalar};
  Scalar minus{aclCreateScalar(&minus_, ACL_FLOAT), aclDestroyScalar};

  aclTensor *view(void *ptr, aclDataType type, Dims shape, Dims strides,
                  std::int64_t extent, std::int64_t offset = 0) {
    Descriptor result(aclCreateTensor(shape.data(), shape.size(), type, strides.data(), offset,
                                      ACL_FORMAT_ND, &extent, 1, ptr), aclDestroyTensor);
    if (!result) throw std::runtime_error("cannot create RoPE view");
    views_.push_back(std::move(result));
    return views_.back().get();
  }

  template<auto Query, auto Launch, class... Args>
  void submit(const char *op, Args... args) {
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check(Query(args..., &bytes, &executor), op);
    if (!executor) throw std::runtime_error(std::string(op) + " returned no executor");
    auto &workspace = GetWorkspacePool().Ensure(stream_, bytes);
    check(Launch(workspace.buf, bytes, executor, stream_), op);
  }

  void *scratch(const char *slot, std::int64_t count) {
    return GetWorkspacePool().Ensure(stream_, sizeof(float) * count, slot).buf;
  }

  void convert(aclTensor *src, aclDataType from, aclTensor *dest, aclDataType to) {
    if (from == to)
      submit<aclnnInplaceCopyGetWorkspaceSize, aclnnInplaceCopy>("RoPE copy", dest, src);
    else
      submit<aclnnCastGetWorkspaceSize, aclnnCast>("RoPE cast", src, to, dest);
  }

public:
  explicit Rotation(aclrtStream stream) : stream_(stream) {
    if (!plus || !minus) throw std::runtime_error("cannot create RoPE signs");
  }

  void execute(const Contract::Args &a, const Contract::Attrs &attrs) {
    const std::int64_t rows = a.positions.numel(), width = a.cos_sin_cache.size(1);
    if (!rows || !width) return;
    const std::int64_t half = width / 2, table_rows = a.cos_sin_cache.size(0);
    auto *indices = view(const_cast<void *>(a.positions.data()), ACL_INT64, {rows}, {1}, rows);
    const auto type = dtype(a.cos_sin_cache);
    auto *table = view(const_cast<void *>(a.cos_sin_cache.data()), type,
                       {table_rows, width}, {width, 1}, table_rows * width);
    void *packed = scratch("rope.cache", rows * width);
    auto *selected = view(packed, type, {rows, width}, {width, 1}, rows * width);
    submit<aclnnIndexSelectGetWorkspaceSize, aclnnIndexSelect>("RoPE gather", table, 0, indices, selected);

    const auto coefficients = [&](std::int64_t offset, const char *slot) {
      auto *lane = view(packed, type, {rows, 1, half}, {width, half, 1}, rows * width, offset);
      auto *result = view(scratch(slot, rows * half), ACL_FLOAT, {rows, 1, half},
                          {half, half, 1}, rows * half);
      convert(lane, type, result, ACL_FLOAT);
      return result;
    };
    auto *cosine = coefficients(0, "rope.cos");
    auto *sine = coefficients(half, "rope.sin");

    const auto rotate = [&](const Tensor &t) {
      const auto size = attrs.head_size;
      const std::int64_t heads = t.numel() / rows / size, elements = rows * heads * half;
      const Dims shape{rows, heads, half};
      const auto lane = [&](std::int64_t offset) {
        return view(const_cast<void *>(t.data()), dtype(t), shape,
                    {heads * size, size, attrs.is_neox ? 1 : 2}, t.numel(),
                    attrs.rope_dim_offset + offset);
      };
      const auto dense = [&](const char *slot) {
        return view(scratch(slot, elements), ACL_FLOAT, shape, {heads * half, half, 1}, elements);
      };
      auto *first = lane(0), *second = lane(attrs.is_neox ? half : 1);
      auto *x = dense("rope.x"), *y = dense("rope.y");
      convert(first, dtype(t), x, ACL_FLOAT);
      convert(second, dtype(t), y, ACL_FLOAT);
      auto *u = dense("rope.u"), *v = dense("rope.v"), *sum = dense("rope.sum");
      // Both inputs are now independent of the in-place destination.
      const auto combine = [&](aclTensor *left, aclTensor *right, aclScalar *sign, aclTensor *dest) {
        submit<aclnnMulGetWorkspaceSize, aclnnMul>("RoPE cos product", left, cosine, u);
        submit<aclnnMulGetWorkspaceSize, aclnnMul>("RoPE sin product", right, sine, v);
        submit<aclnnAddGetWorkspaceSize, aclnnAdd>("RoPE sum", u, v, sign, sum);
        convert(sum, ACL_FLOAT, dest, dtype(t));
      };
      combine(x, y, attrs.inverse ? plus.get() : minus.get(), first);
      combine(y, x, attrs.inverse ? minus.get() : plus.get(), second);
    };
    rotate(a.query);
    if (a.key) rotate(*a.key);
    check(aclrtSynchronizeStream(stream_), "complete ACLNN RoPE");
  }

  ~Rotation() {
    if (std::uncaught_exceptions() && aclrtSynchronizeStream(stream_) != ACL_SUCCESS) {
      for (auto &descriptor : views_) descriptor.release();
      plus.release();
      minus.release();
    }
  }
};
} // namespace infini::ops::ascend::rope
