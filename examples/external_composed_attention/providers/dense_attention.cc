#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/softmax.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Attention = contracts::FlashAttnWithKvcache;
using Gemm = contracts::Gemm;
using Softmax = contracts::Softmax;

constexpr std::size_t alignment = 256;
constexpr Softmax::Attrs softmax_attrs{-1};
const Gemm::Attrs output_attrs{1.f, 0, 0, true};
const Policy gemm_policy{std::string("lm.native.nvidia.gemm.0:") + Gemm::hash};
const Policy softmax_policy{std::string("lm.native.nvidia.softmax.0:") + Softmax::hash};

struct Dependencies {
  const sdk::Registry &registry;
  Policy gemm;
  Policy softmax;
};

Dependencies dependencies(const sdk::Registry &local, bool use_host) {
  if (use_host)
    return {sdk::global_registry(), gemm_policy, softmax_policy};
  return {local, {}, {}};
}

Gemm::Attrs score_attrs(const Attention::Args &args, const Attention::Attrs &attrs) {
  const double scale = attrs.softmax_scale.value_or(1.0 / std::sqrt(double(args.q.size(3))));
  return {static_cast<float>(scale), 0, 1, true};
}

Tensor head_view(const Tensor &tensor, std::size_t batch, std::size_t head) {
  const auto offset = batch * tensor.stride(0) + head * tensor.stride(2);
  auto *address = const_cast<void *>(tensor.data());
  if (address && offset)
    address = static_cast<float *>(address) + offset;
  return Tensor(address, {tensor.size(1), tensor.size(3)}, DataType::kFloat32,
                tensor.device(), {tensor.stride(1), tensor.stride(3)});
}

struct Intermediates {
  std::size_t bytes_per_matrix;
  std::size_t reserved_bytes;
  Tensor scores;
  Tensor probabilities;

  Intermediates(const Attention::Args &args, void *base)
      : bytes_per_matrix(args.q.size(1) * args.k_cache.size(1) * sizeof(float)),
        reserved_bytes((2 * bytes_per_matrix + alignment - 1) & ~(alignment - 1)),
        scores(base, {args.q.size(1), args.k_cache.size(1)}, DataType::kFloat32, args.q.device()),
        probabilities(base ? static_cast<char *>(base) + bytes_per_matrix : nullptr,
                      scores.shape(), DataType::kFloat32, args.q.device()) {}
};

Support supported(const Context &context, const Attention::Args &args,
                  const Attention::Attrs &attrs) {
  if (context.device.type() != Device::Type::kNvidia || args.q.dtype() != DataType::kFloat32)
    return Support::No("composed attention requires NVIDIA float32");
  if (args.cache_seqlens || args.block_table || args.k || args.v || args.rotary_cos ||
      args.rotary_sin || args.cache_batch_idx || args.cache_leftpad || args.alibi_slopes ||
      args.softmax_lse || attrs.causal || attrs.window_size[0] != -1 ||
      attrs.window_size[1] != -1 || attrs.softcap || attrs.num_splits)
    return Support::No("composed attention requires dense full-length read-only caches and no masking or auxiliary output");
  for (const auto *tensor : {&args.q, &args.k_cache, &args.v_cache, &args.out})
    if (!tensor->IsContiguous())
      return Support::No("composed attention requires contiguous batch, sequence, head, dimension layout");
  if (attrs.softmax_scale && std::abs(*attrs.softmax_scale) > std::numeric_limits<float>::max())
    return Support::No("composed attention scale exceeds float32 range");
  const auto max = std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
  if (args.q.size(1) > (max - alignment) / (2 * sizeof(float)) / args.k_cache.size(1))
    return Support::No("composed attention workspace size overflows");
  return Support::Yes();
}

Support check_children(const Dependencies &children, const Context &context,
                       const Attention::Args &args, const Attention::Attrs &attrs) {
  const Intermediates temp(args, nullptr);
  const auto &registry = children.registry;
  auto score = registry.can_prepare<Gemm>(context, {head_view(args.q, 0, 0),
      head_view(args.k_cache, 0, 0), temp.scores}, score_attrs(args, attrs), children.gemm);
  if (!score)
    return score;
  auto normalize = registry.can_prepare<Softmax>(context, {temp.scores, temp.probabilities},
                                                 softmax_attrs, children.softmax);
  if (!normalize)
    return normalize;
  return registry.can_prepare<Gemm>(context, {temp.probabilities, head_view(args.v_cache, 0, 0),
      head_view(args.out, 0, 0)}, output_attrs, children.gemm);
}

class DenseAttention final : public sdk::Kernel<Attention> {
public:
  DenseAttention(const Dependencies &children, const Context &context, const Attention::Args &args,
                 const Attention::Attrs &attrs)
      : DenseAttention(children, context, args, attrs, Intermediates(args, nullptr)) {}

  std::size_t workspace_size_in_bytes() const override { return workspace_bytes_; }
  bool capture_safe() const override {
    return scores_.capture_safe() && normalize_.capture_safe() && output_.capture_safe();
  }

  void execute(const Context &context, const Attention::Args &args,
               const Attention::Attrs &) override {
    check_workspace(context, args);
    const Intermediates temp(args, context.workspace);
    auto child_context = context;
    child_context.workspace = child_bytes_ ? static_cast<char *>(context.workspace) + temp.reserved_bytes : nullptr;
    child_context.workspace_size_in_bytes = child_bytes_;
    const auto heads_per_kv = args.q.size(2) / args.k_cache.size(2);
    const auto visit_heads = [&](const auto &visit) {
      for (std::size_t batch = 0; batch < args.q.size(0); ++batch) {
        for (std::size_t head = 0; head < args.q.size(2); ++head) {
          const auto kv_head = head / heads_per_kv;
          visit(Gemm::Args{head_view(args.q, batch, head),
                           head_view(args.k_cache, batch, kv_head), temp.scores},
                Gemm::Args{temp.probabilities, head_view(args.v_cache, batch, kv_head),
                           head_view(args.out, batch, head)});
        }
      }
    };
    const Softmax::Args normalization{temp.scores, temp.probabilities};
    normalize_.validate_execution(child_context, normalization);
    visit_heads([&](const Gemm::Args &scores, const Gemm::Args &output) {
      scores_.validate_execution(child_context, scores);
      output_.validate_execution(child_context, output);
    });
    visit_heads([&](const Gemm::Args &scores, const Gemm::Args &output) {
      scores_.run(child_context, scores);
      normalize_.run(child_context, normalization);
      output_.run(child_context, output);
    });
  }

private:
  DenseAttention(const Dependencies &children, const Context &context, const Attention::Args &args,
                 const Attention::Attrs &attrs, const Intermediates &temp)
      : scores_(children.registry.prepare<Gemm>(context, {head_view(args.q, 0, 0),
            head_view(args.k_cache, 0, 0), temp.scores}, score_attrs(args, attrs), children.gemm)),
        normalize_(children.registry.prepare<Softmax>(
            context, {temp.scores, temp.probabilities}, softmax_attrs, children.softmax)),
        output_(children.registry.prepare<Gemm>(context, {temp.probabilities,
            head_view(args.v_cache, 0, 0), head_view(args.out, 0, 0)}, output_attrs, children.gemm)),
        child_bytes_(std::max({scores_.workspace_size_in_bytes(), normalize_.workspace_size_in_bytes(),
                               output_.workspace_size_in_bytes()})) {
    if (child_bytes_ > std::numeric_limits<std::size_t>::max() - temp.reserved_bytes)
      throw std::overflow_error("composed child workspace size overflows");
    workspace_bytes_ = temp.reserved_bytes + child_bytes_;
  }

  void check_workspace(const Context &context, const Attention::Args &args) const {
    const auto start = reinterpret_cast<std::uintptr_t>(context.workspace);
    if (start % alignment || start > std::numeric_limits<std::uintptr_t>::max() - workspace_bytes_)
      throw std::invalid_argument("composed attention requires a valid 256-byte-aligned workspace");
    const auto end = start + workspace_bytes_;
    for (const auto *tensor : {&args.q, &args.k_cache, &args.v_cache, &args.out}) {
      const auto tensor_start = reinterpret_cast<std::uintptr_t>(tensor->data());
      const auto tensor_end = tensor_start + tensor->numel() * sizeof(float);
      if (tensor_start < end && start < tensor_end)
        throw std::invalid_argument("composed attention workspace overlaps a live tensor");
    }
  }

  sdk::Plan<Gemm> scores_;
  sdk::Plan<Softmax> normalize_;
  sdk::Plan<Gemm> output_;
  std::size_t child_bytes_;
  std::size_t workspace_bytes_;
};

void register_attention(sdk::Registry &registry, bool use_host) {
  registry.add_composed<Attention>(
      "external.nvidia.attention_with_kv_cache.composed", Device::Type::kNvidia, supported,
      [use_host](const sdk::Registry &local, const Context &context,
                 const Attention::Args &args, const Attention::Attrs &attrs) {
        return check_children(dependencies(local, use_host), context, args, attrs);
      },
      [use_host](const sdk::Registry &local, const Context &context,
                 const Attention::Args &args, const Attention::Attrs &attrs) {
        return std::make_unique<DenseAttention>(dependencies(local, use_host), context, args, attrs);
      });
}

void register_local_attention(sdk::Registry &registry) { register_attention(registry, false); }
} // namespace

namespace infini::ops::examples {
// The installed NVIDIA demo explicitly chooses the pinned host implementations.
INFINIOPS_INTERNAL void register_composed_attention_using_host(sdk::Registry &registry) {
  register_attention(registry, true);
}
} // namespace infini::ops::examples

struct external_nvidia_composed_attention final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_local_attention(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_nvidia_composed_attention)
