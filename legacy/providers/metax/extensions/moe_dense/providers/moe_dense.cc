#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>

#include "blas_handle.h"
#include "dense_device.h"
#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/moe_fused_dense.h>

#include <algorithm>
#include <climits>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::maca_moe;
using Contract = contracts::MoeFusedDense;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.moe_fused_dense.0";
constexpr std::size_t blas_scratch_size = 4 * 1024 * 1024;
constexpr unsigned threads = 256;

struct Layout {
  Problem problem{};
  std::size_t inverse{}, packed{}, gate_up{}, activation{}, projected{}, a{}, b{}, c{}, scratch{}, bytes{};
};

Layout layout_for(const Contract::Args &args, const Contract::Attrs &attrs) {
  using namespace moe_detail;
  const auto tokens = args.hidden.size(0), width = args.hidden.size(1),
             intermediate = args.w2.size(2), experts = args.w2.size(0), topk = args.ids.size(1);
  const auto pairs = Product(tokens, topk);
  const auto block = static_cast<std::size_t>(attrs.block_size);
  std::size_t capacity = 0, blocks = 0;
  Require(rules::moe_align_detail::capacity(pairs, experts, block, capacity, blocks));
  const bool compact = block == 1 || tokens < block;
  const auto rows = compact ? pairs : Product(blocks, block);
  for (const auto value : {tokens, width, Product(2, intermediate), experts, topk,
                           pairs, block, capacity, blocks, rows})
    Bound(value);

  Layout layout;
  layout.problem = {int(tokens), int(width), int(intermediate), int(experts), int(topk), int(pairs),
                    int(block), int(capacity), compact ? 1 : int(block), compact ? int(pairs) : int(blocks), int(rows)};
  const auto offset = [&](std::size_t bytes) {
    const auto at = layout.bytes;
    Require(bytes <= std::numeric_limits<std::size_t>::max() - 255 - at);
    layout.bytes += (bytes + 255) & ~std::size_t(255);
    return at;
  };
  const auto item = args.hidden.element_size();
  const auto plane = [&](std::size_t cols) { return Product(Product(rows, cols), item); };
  layout.inverse = offset(Product(pairs, sizeof(std::int32_t)));
  layout.packed = offset(compact ? 0 : plane(width));
  layout.gate_up = offset(plane(2 * intermediate));
  layout.activation = offset(plane(intermediate));
  layout.projected = offset(plane(width));
  const auto table = Product(static_cast<std::size_t>(layout.problem.batches), sizeof(void *));
  layout.a = offset(table);
  layout.b = offset(table);
  layout.c = offset(table);
  layout.scratch = offset(blas_scratch_size);
  return layout;
}

std::vector<Tensor> tensor_views(const Contract::Args &args) {
  std::vector<Tensor> tensors{args.output, args.hidden, args.w13, args.w2, args.weights, args.ids,
                              args.sorted, args.experts, args.total};
  if (args.bias1)
    tensors.push_back(*args.bias1);
  if (args.bias2)
    tensors.push_back(*args.bias2);
  return tensors;
}

Support supports_storage(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto valid = Contract::validate(context, args, attrs, true);
  if (!valid)
    return valid;
  if (args.hidden.size(1) % 8 || args.w2.size(2) % 8 || args.w2.size(0) > 1024)
    return Support::No("MetaX expert compute requires aligned channels and at most 1024 experts");
  for (const auto &tensor : tensor_views(args)) {
    if (!tensor.IsContiguous())
      return Support::No("MetaX expert compute requires contiguous operands");
  }
  for (const auto *t : {&args.hidden, &args.w13, &args.w2}) {
    if (reinterpret_cast<std::uintptr_t>(t->data()) % 16)
      return Support::No("MetaX expert matrices must be aligned to 16 bytes");
  }
  try {
    layout_for(args, attrs);
  } catch (const std::invalid_argument &) {
    return Support::No("MetaX expert compute exceeds its launch or workspace bounds");
  }
  return Support::Yes();
}

unsigned grid(std::size_t size) {
  return static_cast<unsigned>(std::min<std::size_t>(1 + (size - 1) / threads, 65535));
}

void launch_status(mcError_t status) {
  if (status != mcSuccess)
    throw std::runtime_error(mcGetErrorString(status));
}

struct DenseBlasTag {};

template <class T>
void execute(const Contract::Args &args, const Layout &layout, char *workspace,
             mcStream_t stream, mcblasHandle_t handle, macaDataType_t dtype) {
  const auto p = layout.problem;
  const bool compact = p.matrix_rows == 1;
  auto *inverse = reinterpret_cast<std::int32_t *>(workspace + layout.inverse);
  const Routes routes{static_cast<const std::int32_t *>(args.sorted.data()),
                      static_cast<const std::int32_t *>(args.experts.data()),
                      static_cast<const std::int32_t *>(args.total.data()), inverse};
  auto *staged = reinterpret_cast<T *>(workspace + layout.packed);
  auto *gate_up = reinterpret_cast<T *>(workspace + layout.gate_up);
  auto *activation = reinterpret_cast<T *>(workspace + layout.activation);
  auto *projected = reinterpret_cast<T *>(workspace + layout.projected);
  auto **a = reinterpret_cast<const void **>(workspace + layout.a);
  auto **b = reinterpret_cast<const void **>(workspace + layout.b);
  auto **c = reinterpret_cast<void **>(workspace + layout.c);
  const auto *hidden = static_cast<const T *>(args.hidden.data());
  const auto submit = [&](const T *input, const Tensor &weights, T *output,
                          const std::optional<Tensor> &bias, int cols_in, int cols_out,
                          bool token_input) {
    if (bias) {
      const auto count = static_cast<std::size_t>(p.storage_rows) * cols_out;
      seed_bias<<<grid(count), threads, 0, stream>>>(p, routes, static_cast<const T *>(bias->data()), output, cols_out);
    }
    make_tables<<<grid(p.batches), threads, 0, stream>>>(
        p, routes, input, static_cast<const T *>(weights.data()), output, a, b, c, cols_in, cols_out, token_input);
    launch_status(mcPeekAtLastError());
    const float alpha = 1.f, beta = bias ? 1.f : 0.f;
    maca::check(mcblasGemmBatchedEx(handle, MCBLAS_OP_T, MCBLAS_OP_N, cols_out, p.matrix_rows, cols_in,
        &alpha, a, dtype, cols_in, b, dtype, cols_in, &beta, c, dtype, cols_out, p.batches,
        MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT), "dispatch expert matrices");
  };
  launch_status(mcMemsetAsync(inverse, 0xff, static_cast<std::size_t>(p.pairs) * sizeof(*inverse), stream));
  invert_routes<<<grid(p.capacity), threads, 0, stream>>>(p, routes);
  if (!compact) {
    const auto count = static_cast<std::size_t>(p.storage_rows) * p.width;
    gather_input<<<grid(count), threads, 0, stream>>>(p, routes, hidden, staged);
  }
  submit(compact ? hidden : staged, args.w13, gate_up, args.bias1, p.width, 2 * p.intermediate, compact);
  swiglu<<<grid(static_cast<std::size_t>(p.storage_rows) * p.intermediate), threads, 0, stream>>>(p, gate_up, activation);
  submit(activation, args.w2, projected, args.bias2, p.intermediate, p.width, false);
  auto output = args.output;
  reduce_routes<<<grid(static_cast<std::size_t>(p.tokens) * p.width), threads, 0, stream>>>(
      p, routes, projected, static_cast<const float *>(args.weights.data()), static_cast<T *>(output.data()));
  launch_status(mcPeekAtLastError());
}

class NativeDense final : public MoeFusedDense {
public:
  NativeDense(Tensor out, const Tensor hidden, const Tensor w13, const Tensor w2, const Tensor weights,
              const Tensor ids, const Tensor sorted, const Tensor experts, const Tensor total,
              std::size_t block, const std::optional<Tensor> bias1, const std::optional<Tensor> bias2)
      : MoeFusedDense(out, hidden, w13, w2, weights, ids, sorted, experts, total, block, bias1, bias2),
        layout_(layout_for({out, hidden, w13, w2, weights, ids, sorted, experts, total, bias1, bias2},
                           {static_cast<std::int64_t>(block)})), owner_(maca::current_context()) {
    const auto live = maca::check_stream(Context(out.device()), owner_);
    if (!live)
      throw std::invalid_argument(live.reason);
    maca::worker_handle<DenseBlasTag>(out.device().index(), owner_);
  }

  static bool supports(Tensor out, const Tensor hidden, const Tensor w13, const Tensor w2, const Tensor weights,
                       const Tensor ids, const Tensor sorted, const Tensor experts, const Tensor total,
                       std::size_t block, const std::optional<Tensor> bias1, const std::optional<Tensor> bias2) {
    return block <= INT_MAX && bool(supports_storage(Context(out.device()),
        {out, hidden, w13, w2, weights, ids, sorted, experts, total, bias1, bias2}, {static_cast<std::int64_t>(block)}));
  }

  std::size_t workspace_size_in_bytes() const override { return layout_.bytes; }

  void operator()(Tensor out, const Tensor hidden, const Tensor w13, const Tensor w2, const Tensor weights,
                  const Tensor ids, const Tensor sorted, const Tensor experts, const Tensor total,
                  std::size_t block, const std::optional<Tensor> bias1, const std::optional<Tensor> bias2) const override {
    Invocation(out, hidden, w13, w2, weights, ids, sorted, experts, total, block, bias1, bias2);
    const Contract::Args args{out, hidden, w13, w2, weights, ids, sorted, experts, total, bias1, bias2};
    const Contract::Attrs attrs{static_cast<std::int64_t>(block)};
    Context context(out.device());
    context.stream = stream_;
    const auto valid = Contract::validate(context, args, attrs, true);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    const auto live = maca::check_stream(context, maca::current_context());
    if (!live)
      throw std::invalid_argument(live.reason);
    moe_detail::Workspace(workspace_, workspace_size_in_bytes_, layout_.bytes, tensor_views(args));
    auto *storage = static_cast<char *>(workspace_);
    auto stream = static_cast<mcStream_t>(stream_);
    const auto handle = maca::worker_handle<DenseBlasTag>(out.device().index(), owner_);
    maca::check(mcblasSetStream(handle, stream), "set expert stream");
    maca::check(mcblasSetWorkspace(handle, storage + layout_.scratch, blas_scratch_size), "set expert workspace");
    maca::check(mcblasSetPointerMode(handle, MCBLAS_POINTER_MODE_HOST), "set expert scalar mode");
    maca::check(mcblasSetMathMode(handle, MCBLAS_DEFAULT_MATH), "set expert arithmetic mode");
    if (out.dtype() == DataType::kFloat16)
      execute<__half>(args, layout_, storage, stream, handle, MACA_R_16F);
    else
      execute<__maca_bfloat16>(args, layout_, storage, stream, handle, MACA_R_16BF);
  }

private:
  Layout layout_;
  maca::ContextIdentity owner_;
};

struct Mapping : compat::MoeFusedDenseCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
    const auto valid = supports_storage(context, args, attrs);
    return valid ? maca::check_stream(context, maca::current_context()) : valid;
  }
};

struct metax_moe_dense_compute final {
  static void publish(sdk::Registry &registry);
};

void metax_moe_dense_compute::publish(sdk::Registry &registry) {
  compat::add_overload<MoeFusedDense, NativeDense, Mapping::Invocation>(registry, "MoeFusedDense", provider_id, device, 0);
  compat::add_canonical_native_view<MoeFusedDense, NativeDense, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_moe_dense_compute)
