#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>

#include "blas_handle.h"
#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/i8_gemm.h>

#include <algorithm>
#include <climits>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::I8Gemm;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.i8_gemm.0";
constexpr std::size_t blas_workspace = 4 * 1024 * 1024;
constexpr std::size_t alignment = 256;

struct Layout {
  std::size_t m, n;
  std::int64_t cr, cc, ar, br, sar, sbr, biasr, biasc;
};

#include "gemm_epilogue.inl"

Support qualify(const Context &context, const Contract::Args &args) {
  const auto valid = Contract::validate(context, args, {}, true);
  if (!valid)
    return valid;
  const auto m = args.c.size(0), n = args.c.size(1), k = args.a.size(1);
  const auto ar = args.a.stride(0), br = args.b.stride(1);
  if (m > INT_MAX || n > INT_MAX || k > INT_MAX / 16384 || n % 4 || k % 4 ||
      args.a.stride(1) != 1 || args.b.stride(0) != 1 ||
      ar < static_cast<std::int64_t>(k) || br < static_cast<std::int64_t>(k) ||
      ar > INT_MAX || br > INT_MAX || ar % 4 || br % 4 ||
      args.a_scale.stride(0) < 1 || args.b_scale.stride(0) < 1 ||
      reinterpret_cast<std::uintptr_t>(args.a.data()) % 4 || reinterpret_cast<std::uintptr_t>(args.b.data()) % 4)
    return Support::No("MetaX I8 GEMM requires aligned matrices and safe signed INT32 accumulation");
  constexpr auto maximum = std::numeric_limits<std::size_t>::max() - (alignment - 1) - blas_workspace;
  if (m > maximum / n / sizeof(std::int32_t))
    return Support::No("MetaX I8 GEMM workspace size exceeds the addressable range");
  return Support::Yes();
}

bool workspace_aliases(const void *workspace, std::size_t size, const Tensor &operand) {
  std::size_t bytes = 0;
  if (!rules::unary_detail::byte_span(operand, bytes))
    return true;
  const auto a = reinterpret_cast<std::uintptr_t>(workspace);
  const auto b = reinterpret_cast<std::uintptr_t>(operand.data());
  return bytes && (a <= b ? b - a < size : a - b < bytes);
}

template <class T>
void epilogue(Tensor output, const std::int32_t *accum, const Tensor &scale_a, const Tensor &scale_b,
              const std::optional<Tensor> &bias, Layout layout, mcStream_t stream) {
  constexpr unsigned threads = 256;
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (layout.m * layout.n - 1) / threads, 65535));
  Post<<<blocks, threads, 0, stream>>>(static_cast<T *>(output.data()), accum,
      static_cast<const float *>(scale_a.data()), static_cast<const float *>(scale_b.data()),
      bias ? static_cast<const T *>(bias->data()) : nullptr, layout);
}

struct I8BlasTag {};

class NativeGemm final : public I8Gemm {
public:
  NativeGemm(Tensor c, const Tensor a, const Tensor as, const Tensor b, const Tensor bs, const std::optional<Tensor> bias)
      : I8Gemm(c, a, as, b, bs, bias), metadata_(Contract::metadata({c, a, as, b, bs, bias})),
        owner_(maca::current_context()), layout_{c.size(0), c.size(1), c.stride(0), c.stride(1),
        a.stride(0), b.stride(1), as.stride(0), bs.stride(0), bias ? bias->stride(0) : 0, bias ? bias->stride(1) : 0},
        scratch_((layout_.m * layout_.n * sizeof(std::int32_t) + alignment - 1) & ~(alignment - 1)) {
    const auto live = maca::check_stream(Context(c.device()), owner_);
    if (!live)
      throw std::invalid_argument(live.reason);
    maca::worker_handle<I8BlasTag>(c.device().index(), owner_);
  }

  static bool supports(const Tensor &c, const Tensor &a, const Tensor &as, const Tensor &b,
                       const Tensor &bs, const std::optional<Tensor> &bias) {
    return bool(qualify(Context(c.device()), {c, a, as, b, bs, bias}));
  }

  std::size_t workspace_size_in_bytes() const override { return scratch_ + blas_workspace; }

  void operator()(Tensor c, const Tensor a, const Tensor as, const Tensor b, const Tensor bs,
                  const std::optional<Tensor> bias) const override {
    const Contract::Args args{c, a, as, b, bs, bias};
    Context context(c.device());
    context.stream = stream_;
    const auto valid = qualify(context, args);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    if (!Contract::matches_metadata(args, metadata_))
      throw std::invalid_argument("MetaX I8 GEMM differs from its prepared metadata");
    const auto live = maca::check_stream(context, maca::current_context());
    if (!live)
      throw std::invalid_argument(live.reason);
    const auto required = workspace_size_in_bytes();
    if (!workspace_ || workspace_size_in_bytes_ < required || reinterpret_cast<std::uintptr_t>(workspace_) % alignment)
      throw std::invalid_argument("MetaX I8 GEMM needs aligned caller workspace");
    for (const Tensor *tensor : {&args.c, &args.a, &args.b, &args.a_scale, &args.b_scale, bias ? &*bias : nullptr})
      if (tensor && workspace_aliases(workspace_, required, *tensor))
        throw std::invalid_argument("MetaX I8 GEMM workspace aliases an operand");

    const auto handle = maca::worker_handle<I8BlasTag>(c.device().index(), owner_);
    const auto stream = static_cast<mcStream_t>(stream_);
    maca::check(mcblasSetStream(handle, stream), "set I8 GEMM stream");
    maca::check(mcblasSetWorkspace(handle, static_cast<char *>(workspace_) + scratch_, blas_workspace), "set I8 GEMM workspace");
    maca::check(mcblasSetPointerMode(handle, MCBLAS_POINTER_MODE_HOST), "set I8 GEMM scalar mode");
    maca::check(mcblasSetMathMode(handle, MCBLAS_DEFAULT_MATH), "set I8 GEMM arithmetic mode");
    const std::int32_t alpha = 1, beta = 0;
    maca::check(mcblasGemmEx(handle, MCBLAS_OP_T, MCBLAS_OP_N, int(layout_.n), int(layout_.m), int(a.size(1)),
        &alpha, b.data(), MACA_R_8I, int(layout_.br), a.data(), MACA_R_8I, int(layout_.ar),
        &beta, workspace_, MACA_R_32I, int(layout_.n), MCBLAS_COMPUTE_32I, MCBLAS_GEMM_DEFAULT), "submit signed I8 GEMM");
    const auto *accum = static_cast<const std::int32_t *>(workspace_);
    switch (c.dtype()) {
      case DataType::kFloat16: epilogue<__half>(c, accum, as, bs, bias, layout_, stream); break;
      case DataType::kBFloat16: epilogue<__maca_bfloat16>(c, accum, as, bs, bias, layout_, stream); break;
      case DataType::kFloat32: epilogue<float>(c, accum, as, bs, bias, layout_, stream); break;
      default: throw std::logic_error("invalid prepared MetaX I8 GEMM dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }

private:
  Contract::Metadata metadata_;
  maca::ContextIdentity owner_;
  Layout layout_;
  std::size_t scratch_;
};

struct Mapping : compat::I8GemmCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
    const auto valid = qualify(context, args);
    return valid ? maca::check_stream(context, maca::current_context()) : valid;
  }
};

struct metax_i8_gemm final {
  static void publish(sdk::Registry &registry);
};

void metax_i8_gemm::publish(sdk::Registry &registry) {
  compat::add_overload<I8Gemm, NativeGemm, Mapping::Invocation>(registry, "I8Gemm", provider_id, device, 0);
  compat::add_canonical_native_view<I8Gemm, NativeGemm, Mapping>(registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_i8_gemm)
