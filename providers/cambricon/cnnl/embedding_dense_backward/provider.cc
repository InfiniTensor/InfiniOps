#include "indices.h"
#include "../common/runtime.h"
#include "../common/workspace.h"
#include <infini/ops/contracts/embedding_dense_backward.h>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
namespace rt = infini::rt::runtime;
using Op = contracts::EmbeddingDenseBackward;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &attrs) {
  constexpr auto limit = std::numeric_limits<int>::max();
  // CNNL EmbeddingBackward documents an index range bounded by 2^24.
  constexpr std::size_t max_rows = std::size_t{1} << 24;
  if (ctx.device.type() != device || !ctx.stream || attrs.scale_grad_by_freq ||
      a.grad_weight.size(0) > max_rows || a.indices.numel() > std::size_t(limit / 2) ||
      (a.grad_output.dtype() != DataType::kBFloat16 && a.grad_output.dtype() != DataType::kFloat32))
    return Support::No("CNNL embedding backward requires a queue, BF16/FP32, <=2^24 rows and no frequency scaling");
  for (const auto *t : {&a.grad_weight, &a.grad_output, &a.indices})
    if (t->device() != ctx.device || !t->IsContiguous() || !t->numel() || t->numel() > std::size_t(limit))
      return Support::No("CNNL embedding backward requires nonempty dense tensors within INT32 length");
  int current = -1;
  vendor::check<true>(cnrtGetDevice(&current) == cnrtSuccess, "query CNNL embedding device");
  if (current < 0 || std::size_t(current) != ctx.device.index())
    return Support::No("CNNL embedding backward requires its owning current device");
  return Support::Yes();
}

vendor::Descriptor matrix(const Tensor &t, DataType dtype) {
  const int64_t dims[] = {int64_t(t.size(0)), int64_t(t.size(1))};
  const int64_t strides[] = {dims[1], 1};
  return vendor::create_descriptor<true>(dtype, 2, dims, strides);
}

// Bind the scratch layout and reduction path together at preparation.
bool use_compact_table(const Op::Args &a) {
#ifdef INFINIOPS_CAMBRICON_COMPACT_EMBEDDING
  if (a.grad_output.dtype() != DataType::kBFloat16 ||
      a.indices.numel() > cambricon::embedding_max_tokens)
    return false;
  const auto rows = a.grad_weight.size(0), width = a.grad_weight.size(1);
  if (width != cambricon::embedding_width || rows < 65536) {
    // Keep the established default. Additional sparse tables require explicit opt-in.
    if (!((width == cambricon::embedding_width && rows >= 32000) ||
          (width == cambricon::embedding_wide_width && rows >= 65536)))
      return false;
    const char *opt = std::getenv("INFINIOPS_EXPERIMENTAL_BF16_EMBEDDING");
    if (!opt || std::strcmp(opt, "1") != 0) return false;
  }
  // CNNL's grouping of duplicate indices is version and device dependent.
  int major = 0, minor = 0, patch = 0;
  cnnlGetLibVersion(&major, &minor, &patch);
  const int ordinal = static_cast<int>(a.grad_weight.device().index());
  cnrtDeviceProp_t prop{};
  int isa = 0, clusters = 0, cores = 0, limit = 0;
  return major == 2 && minor == 2 && patch == 14 &&
         cnrtGetDeviceProperties(&prop, ordinal) == cnrtSuccess &&
         std::strcmp(prop.name, "MLU590-M9D") == 0 &&
         cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, ordinal) == cnrtSuccess && isa == 592 &&
         cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, ordinal) == cnrtSuccess && clusters == 8 &&
         cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, ordinal) == cnrtSuccess && cores == 4 &&
         cnrtDeviceGetAttribute(&limit, cnrtAttrMaxClusterPerUnionLimitTask, ordinal) == cnrtSuccess && limit == 8;
#else
  (void)a;
  return false;
#endif
}

class Plan final : public sdk::Implementation<Op> {
  vendor::Handle handle_;
  vendor::Descriptor indices_, gradient_, output_, narrow_in_, narrow_out_, compact_zero_;
  std::size_t packed_, in_ = 0, out_ = 0, workspace_ = 0;
  static constexpr std::size_t align(std::size_t n) { return (n + 255) & ~std::size_t(255); }

 public:
  explicit Plan(const Op::Args &a) : handle_(vendor::create_handle<true>()),
      gradient_(matrix(a.grad_output, DataType::kFloat32)),
      packed_(align(a.indices.numel() * sizeof(int32_t))) {
    const int64_t n = a.indices.numel(), one = 1;
    // At most 3.2% of the table can be hit. Reserve two packed index
    // vectors and an FP32 result with one slot per token instead of per row.
    const bool compact = use_compact_table(a);
    output_ = matrix(compact ? a.grad_output : a.grad_weight, DataType::kFloat32);
    if (compact)
      compact_zero_ = vendor::create_descriptor<true>(DataType::kBFloat16, 1, &one, &one);
    indices_ = vendor::create_descriptor<true>(DataType::kInt32, 1, &n, &one);
    // Promote once, reduce all duplicate rows in FP32, and round only the final table.
    if (a.grad_output.dtype() == DataType::kBFloat16) {
      narrow_in_ = matrix(a.grad_output, DataType::kBFloat16);
      narrow_out_ = matrix(a.grad_weight, DataType::kBFloat16);
      in_ = align(a.grad_output.numel() * sizeof(float));
      out_ = compact ? in_ : align(a.grad_weight.numel() * sizeof(float));
    }
    vendor::check<true>(cnnlGetEmbeddingBackwardWorkspaceSize(handle_.get(), gradient_.get(),
        output_.get(), false, &workspace_) == CNNL_STATUS_SUCCESS, "query CNNL embedding workspace");
    if (workspace_ > std::numeric_limits<std::size_t>::max() - offset())
      throw std::overflow_error("CNNL embedding workspace overflow");
  }

  std::size_t offset() const { return align(sizeof(int)) + (compact_zero_ ? 2 : 1) * packed_ + in_ + out_; }
  std::size_t workspace_size_in_bytes() const override { return offset() + workspace_; }

  void execute(const Context &ctx, const Op::Args &a, const Op::Attrs &attrs) override {
    vendor::check_workspace(ctx, workspace_size_in_bytes(), {&a.indices, &a.grad_output, &a.grad_weight});
    const auto stream = static_cast<rt::Stream>(ctx.stream);
    auto *base = static_cast<unsigned char *>(ctx.workspace);
    auto *indices = base + align(sizeof(int));
    cambricon::pack_embedding_indices(stream, a.indices.data(), int(a.indices.numel()),
        int(a.grad_weight.size(0)), a.indices.dtype() == DataType::kInt64, indices, base);
    int status = -1;
    if (cnrtGetLastError() != cnrtSuccess || rt::StreamSynchronize(stream) != rt::kSuccess ||
        rt::Memcpy(&status, base, sizeof(status), rt::kMemcpyDeviceToHost) != rt::kSuccess)
      throw std::runtime_error("BANG embedding index validation failed");
    if (status) throw std::out_of_range("Embedding row out of range");
    auto h = handle_.get();
    vendor::check<true>(cnnlSetQueue(h, stream) == CNNL_STATUS_SUCCESS, "CNNL embedding queue");
    const void *grad = a.grad_output.data();
    auto *dst = const_cast<void *>(a.grad_weight.data());
    auto *rows = indices;
    const int padding = int(attrs.padding_idx);
#ifdef INFINIOPS_CAMBRICON_COMPACT_EMBEDDING
    const int count = int(a.indices.numel());
    if (compact_zero_) {
      rows += packed_;
      cambricon::compact_embedding_indices(stream, indices, rows, count);
      vendor::check<true>(cnrtGetLastError() == cnrtSuccess, "compact embedding indices");
    }
#endif
    auto *result = dst;
    if (narrow_in_) {
      auto *wide = rows + packed_;
      vendor::check<true>(cnnlCastDataType(h, narrow_in_.get(), grad, CNNL_CAST_BFLOAT16_TO_FLOAT,
          gradient_.get(), wide) == CNNL_STATUS_SUCCESS, "promote embedding gradient");
      grad = wide;
      result = wide + in_;
    }
    // Padding has a private slot in the compact table, omitted by scatter.
    vendor::check<true>(cnnlEmbeddingBackward(h, compact_zero_ ? -1 : padding, false, indices_.get(),
        rows, gradient_.get(), grad, workspace_ ? base + offset() : nullptr, workspace_,
        output_.get(), result) == CNNL_STATUS_SUCCESS, "CNNL embedding backward");
#ifdef INFINIOPS_CAMBRICON_COMPACT_EMBEDDING
    if (compact_zero_) {
      // The checked device status is zero and remains disjoint from all CNNL scratch.
      vendor::check<true>(cnnlFill_v4(h, compact_zero_.get(), base, narrow_out_.get(), dst)
          == CNNL_STATUS_SUCCESS, "zero embedding gradient");
      cambricon::scatter_embedding_rows(stream, indices, rows, result, dst, count, padding,
                                       int(a.grad_weight.size(1)));
      vendor::check<true>(cnrtGetLastError() == cnrtSuccess, "scatter embedding rows");
      return;
    }
#endif
    if (narrow_out_)
      vendor::check<true>(cnnlCastDataType(h, output_.get(), result, CNNL_CAST_FLOAT_TO_BFLOAT16,
          narrow_out_.get(), dst) == CNNL_STATUS_SUCCESS, "store embedding gradient");
  }
};

struct cambricon_cnnl_embedding_dense_backward final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_embedding_dense_backward::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.embedding_dense_backward:") + Op::hash;
  registry.add<Op>({id, Op::hash, supports,
      [](const Context &, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<Plan>(a);
      }, device});
  registry.set_default<Op>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_embedding_dense_backward)
