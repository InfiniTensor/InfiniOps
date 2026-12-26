#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>

#include "tile_attention.h"
#ifdef INFINIOPS_HYGON_DECODE_PAGE16
#include "decode_page16.h"
extern "C" int hipStreamGetDevice(void *, int *);
#endif

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon;
using Varlen = contracts::FlashAttnVarlenFunc;
using Paged = contracts::FlashAttnWithKvcache;
constexpr auto device = Device::Type::kHygon;
constexpr auto int_limit = std::numeric_limits<int>::max() - attention_tile;

bool active(const Context &ctx) {
  int ordinal = -1;
  return ctx.device.type() == device &&
         cudaGetDevice(&ordinal) == cudaSuccess && ordinal == ctx.device.index();
}

bool geometry(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &o,
              const std::vector<std::int64_t> &window, std::optional<double> scale) {
  if (window.size() != 2 || window[0] != -1 || window[1] != -1 ||
      (scale && (!std::isfinite(*scale) || std::abs(*scale) > std::numeric_limits<float>::max())))
    return false;
  if ((q.dtype() != DataType::kFloat16 && q.dtype() != DataType::kBFloat16) ||
      q.size(-1) != attention_width || q.size(-2) > 65535)
    return false;
  for (const auto *tensor : {&q, &k, &v, &o}) {
    if (tensor->stride(-1) != 1 || tensor->size(0) > int_limit ||
        tensor->size(1) > int_limit ||
        reinterpret_cast<std::uintptr_t>(tensor->data()) % tensor->element_size())
      return false;
  }
  return true;
}

bool page_layout(const Tensor &table) {
  return table.stride(1) == 1 && table.size(0) <= int_limit && table.size(1) <= int_limit &&
         reinterpret_cast<std::uintptr_t>(table.data()) % alignof(int) == 0;
}

bool length_layout(const Tensor &lengths) {
  return lengths.IsContiguous() && lengths.size(0) <= int_limit &&
         reinterpret_cast<std::uintptr_t>(lengths.data()) % alignof(int) == 0;
}

Support qualifies(const Context &ctx, const Varlen::Args &args, const Varlen::Attrs &attrs) {
  if (!active(ctx) || args.alibi_slopes || args.softmax_lse ||
      attrs.max_seqlen_q > int_limit || attrs.max_seqlen_k > int_limit ||
      !length_layout(args.cu_seqlens_q) || !length_layout(args.cu_seqlens_k) ||
      (args.block_table && !page_layout(*args.block_table)) ||
      !geometry(args.q, args.k, args.v, args.out, attrs.window_size, attrs.softmax_scale))
    return Support::No("DTK varlen requires full-window 128-wide FP16/BF16 rows and int32 metadata");
  return Support::Yes();
}

Support qualifies(const Context &ctx, const Paged::Args &args, const Paged::Attrs &attrs) {
  if (!active(ctx) || !args.block_table || !args.cache_seqlens || args.k || args.v ||
      args.rotary_cos || args.rotary_sin || args.cache_batch_idx || args.cache_leftpad ||
      args.alibi_slopes || args.softmax_lse || args.q.size(1) != 1 || attrs.softcap != 0 ||
      attrs.num_splits > 1 || attrs.logical_kv_upper_bound > int_limit ||
      !length_layout(*args.cache_seqlens) || !page_layout(*args.block_table) ||
      !geometry(args.q, args.k_cache, args.v_cache, args.out, attrs.window_size, attrs.softmax_scale))
    return Support::No("DTK paged decode requires read-only full-window 128-wide FP16/BF16 single-token queries");
  return Support::Yes();
}

AttentionInput bind(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &o,
                    const std::optional<Tensor> &table, std::optional<double> scale, bool causal) {
  AttentionInput result{};
  result.q = q.data(); result.k = k.data(); result.v = v.data();
  result.out = const_cast<void *>(o.data());
  result.query_heads = q.size(-2); result.kv_heads = k.size(-2);
  result.query_rows = q.size(0);
  result.q_row_stride = q.stride(0); result.q_head_stride = q.stride(-2);
  result.o_row_stride = o.stride(0); result.o_head_stride = o.stride(-2);
  result.k_head_stride = k.stride(-2); result.v_head_stride = v.stride(-2);
  result.k_row_stride = k.stride(-3); result.v_row_stride = v.stride(-3);
  result.scale = static_cast<float>(scale.value_or(1.0 / std::sqrt(double(attention_width))));
  result.causal = causal;
  if (table) {
    result.page_table = static_cast<const int *>(table->data());
    result.table_row_stride = table->stride(0);
    result.table_width = table->size(1);
    result.physical_blocks = k.size(0);
    result.page_size = k.size(1);
    result.k_block_stride = k.stride(0); result.v_block_stride = v.stride(0);
  } else {
    result.dense_k_rows = k.size(0);
  }
  return result;
}

AttentionInput bind(const Varlen::Args &args, const Varlen::Attrs &attrs) {
  auto result = bind(args.q, args.k, args.v, args.out, args.block_table, attrs.softmax_scale, attrs.causal);
  result.q_offsets = static_cast<const int *>(args.cu_seqlens_q.data());
  result.k_offsets_or_lengths = static_cast<const int *>(args.cu_seqlens_k.data());
  result.batches = args.cu_seqlens_q.size(0) - 1;
  result.max_k = attrs.max_seqlen_k;
  return result;
}

AttentionInput bind(const Paged::Args &args, const Paged::Attrs &attrs) {
  auto result = bind(args.q, args.k_cache, args.v_cache, args.out, args.block_table, attrs.softmax_scale, attrs.causal);
  result.k_offsets_or_lengths = static_cast<const int *>(args.cache_seqlens->data());
  result.batches = args.q.size(0);
  result.max_k = attrs.logical_kv_upper_bound ? attrs.logical_kv_upper_bound : int_limit;
  result.decode = true;
  return result;
}

template<class Contract> class Plan final : public sdk::Implementation<Contract> {
 public:
  explicit Plan(const Context &ctx) : owner_(ctx.device), stream_(ctx.stream) {}
  // Paged decode launches one kernel on its owning stream. Lengths and
  // the page table are read from bindings, never cached by value.
  bool capture_safe() const override {
    return std::is_same_v<Contract, Paged> && stream_ != nullptr;
  }
  void execute(const Context &ctx, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    if (ctx.device != owner_ || ctx.stream != stream_ || !active(ctx))
      throw std::invalid_argument("DTK attention plan requires its owning device and stream");
    auto input = bind(args, attrs);
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
#ifdef INFINIOPS_HYGON_DECODE_PAGE16
    if constexpr (std::is_same_v<Contract, Paged>) {
      if (input.query_rows && stream && args.q.dtype() == DataType::kBFloat16 && input.page_size == attention_tile &&
          input.k_head_stride == attention_width && input.v_head_stride == attention_width) {
        int owner = -1;
        if (hipStreamGetDevice(ctx.stream, &owner) || owner != ctx.device.index())
          throw std::invalid_argument("DTK decode requires the active device's stream");
        decode_page16<<<dim3(input.query_rows, input.query_heads), attention_width, 0, stream>>>(input);
        const auto status = cudaPeekAtLastError();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return;
      }
    }
#endif
    const auto status = args.q.dtype() == DataType::kBFloat16
        ? launch_attention<__nv_bfloat16>(input, stream) : launch_attention<__half>(input, stream);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
 private:
  Device owner_;
  void *stream_;
};

template<class Contract>
void add(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const typename Contract::Args &args, const typename Contract::Attrs &attrs) {
        return qualifies(ctx, args, attrs);
      },
      [](const Context &ctx, const typename Contract::Args &, const typename Contract::Attrs &) {
        return std::make_unique<Plan<Contract>>(ctx);
      }, device});
  registry.set_default<Contract>(device, id);
}

struct hygon_dtk_native_attention final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_native_attention::publish(sdk::Registry &registry) {
  add<Varlen>(registry, "hygon.dtk.attention.varlen");
  add<Paged>(registry, "hygon.dtk.attention.paged");
}
}  // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_native_attention)
