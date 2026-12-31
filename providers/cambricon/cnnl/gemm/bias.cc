#include "../common/runtime.h"
#include "../common/workspace.h"
#include <infini/ops/contracts/addmm.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::Addmm;
namespace lib = cambricon::cnnl;

void check(cnnlStatus_t status, const char *operation) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " + cnnlGetErrorString(status));
}

bool valid_queue(const Context &ctx) {
  int current = -1;
  return ctx.device.type() == Device::Type::kCambricon && ctx.stream &&
         cnrtGetDevice(&current) == cnrtSuccess && current >= 0 &&
         static_cast<std::size_t>(current) == ctx.device.index();
}

Support domain(const Context &ctx, const Op::Args &a, const Op::Attrs &v) {
  if (!valid_queue(ctx))
    return Support::No("CNNL bias projection requires a queue on the current MLU");
  const char *override = std::getenv("CAMBRICON_TF32_OVERRIDE");
  if (override && std::strcmp(override, "0"))
    return Support::No("CNNL bias projection excludes forced TF32");
  if (a.out.dtype() != DataType::kBFloat16 || v.full_fp32 || v.alpha != 1.f || v.beta != 1.f)
    return Support::No("CNNL bias projection requires BF16 and unit coefficients");
  const auto k = a.input.size(1), n = a.out.size(1);
  // Dense NT uses K, K, N as its row pitches. Each row holds an
  // integral number of 32-byte vectors. M need not be a multiple.
  if (!a.input.size(0) || !k || !n || k % 16 || n % 16 ||
      a.input.stride(0) != k || a.input.stride(1) != 1 ||
      a.other.stride(0) != 1 || a.other.stride(1) != k ||
      a.out.stride(0) != n || a.out.stride(1) != 1 ||
      (a.bias.ndim() != 1 && (a.bias.ndim() != 2 || a.bias.size(0) != 1)) ||
      a.bias.size(-1) != n || a.bias.stride(-1) != 1)
    return Support::No("CNNL bias projection requires dense NT and a column bias");
  for (const auto *t : {&a.input, &a.other, &a.bias, &a.out})
    if (t->device() != ctx.device || t->numel() > std::numeric_limits<int>::max() ||
        !t->data() || reinterpret_cast<std::uintptr_t>(t->data()) % alignof(std::uint16_t))
      return Support::No("CNNL bias projection requires addressable BF16 and int32 indexing");
  return Support::Yes();
}

template <class T, auto Destroy> struct Destroyer {
  void operator()(T p) const noexcept { (void)Destroy(p); }
};
template <class T, auto Destroy, auto Create> auto make_resource(const char *name) {
  T p = nullptr;
  check(Create(&p), name);
  if (!p) throw std::runtime_error(name);
  return std::unique_ptr<std::remove_pointer_t<T>, Destroyer<T, Destroy>>(p);
}

class Projection final : public sdk::Implementation<Op> {
  lib::Handle handle_ = lib::create_handle<true>();
  lib::Descriptor x_, w_, y_, bias_;
  std::unique_ptr<std::remove_pointer_t<cnnlMatMulDescriptor_t>,
                  Destroyer<cnnlMatMulDescriptor_t, cnnlDestroyMatMulDescriptor>> desc_;
  std::unique_ptr<std::remove_pointer_t<cnnlMatMulAlgo_t>,
                  Destroyer<cnnlMatMulAlgo_t, cnnlDestroyMatMulAlgo>> algo_;
  std::size_t bytes_ = 0;

public:
  Projection(const Context &ctx, const Args &a)
      : desc_(make_resource<cnnlMatMulDescriptor_t, cnnlDestroyMatMulDescriptor,
                             cnnlCreateMatMulDescriptor>("create bias matmul")),
        algo_(make_resource<cnnlMatMulAlgo_t, cnnlDestroyMatMulAlgo,
                             cnnlCreateMatMulAlgo>("create bias algorithm")) {
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "set prepare queue");
    const std::int64_t m = a.input.size(0), k = a.input.size(1), n = a.out.size(1);
    const auto matrix = [](std::int64_t rows, std::int64_t cols, bool transpose = false) {
      const std::int64_t shape[] = {rows, cols};
      const std::int64_t strides[] = {transpose ? 1 : cols, transpose ? rows : 1};
      return lib::create_descriptor<true>(DataType::kBFloat16, 2, shape, strides);
    };
    x_ = matrix(m, k);
    w_ = matrix(k, n, true);
    y_ = matrix(m, n);
    bias_ = matrix(1, n);
    const std::int32_t use_stride = 1, tf32 = 0;
    const cnnlDataType_t compute = CNNL_DTYPE_FLOAT;
    check(cnnlSetMatMulDescAttr(desc_.get(), CNNL_MATMUL_DESC_COMPUTE_TYPE,
                               &compute, sizeof(compute)), "select FP32 accumulation");
    check(cnnlSetMatMulDescAttr(desc_.get(), CNNL_MATMUL_ALLOW_TF32,
                               &tf32, sizeof(tf32)), "disable TF32");
    check(cnnlSetMatMulDescAttr(desc_.get(), CNNL_MATMUL_USE_STRIDE,
                               &use_stride, sizeof(use_stride)), "enable NT strides");
    auto heuristic = make_resource<cnnlMatMulHeuristicResult_t, cnnlDestroyMatMulHeuristicResult,
                                   cnnlCreateMatMulHeuristicResult>("create bias heuristic");
    auto result = heuristic.get();
    int count = 0;
    check(cnnlGetBatchMatMulExAlgoHeuristic(handle_.get(), desc_.get(), x_.get(), w_.get(),
                                            y_.get(), nullptr, 1, &result, &count), "bias heuristic");
    if (result != heuristic.get()) throw std::runtime_error("replaced CNNL heuristic");
    // As for ordinary Gemm, 2.2.14 can leave count zero. Require
    // successful initialization of the returned algorithm in place.
    check(cnnlGetBatchMatMulExHeuristicResult(result, algo_.get(), &bytes_), "bias workspace");
    if (bytes_ > a.out.numel() * sizeof(std::uint16_t))
      throw std::runtime_error("CNNL bias workspace exceeds the eliminated intermediate");
  }

  void bind_bias(const Tensor &bias) {
    check(cnnlSetBatchMatMulExBiasActive(desc_.get(), y_.get(), bias_.get(), bias.data(),
                                         nullptr), "bind projection bias");
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    lib::check_workspace(ctx, bytes_, {&a.input, &a.other, &a.bias, &a.out});
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "bind bias queue");
    // The epilogue stores a live address. Refresh it even on the same queue.
    bind_bias(a.bias);
    constexpr float one = 1.f, zero = 0.f;
    check(cnnlBatchMatMulEx(handle_.get(), desc_.get(), algo_.get(), &one,
                           x_.get(), a.input.data(), w_.get(), a.other.data(), &zero,
                           y_.get(), const_cast<void *>(a.out.data()), bytes_ ? ctx.workspace : nullptr, bytes_),
          "submit bias projection");
  }
};

Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &v) {
  auto valid = domain(ctx, a, v);
  if (!valid) return valid;
  // can_prepare must reject unsupported shapes before the caller commits
  // to Addmm. Only remember successful descriptor probes. No pointers,
  // queues, descriptors or device allocations survive in this table.
  using Key = std::array<std::size_t, 4>;
  static thread_local std::array<Key, 16> known{};
  static thread_local unsigned cursor = 0;
  const Key key{static_cast<std::size_t>(ctx.device.index()),
                a.input.size(0), a.input.size(1), a.out.size(1)};
  for (const auto &entry : known)
    if (entry == key) return Support::Yes();
  try {
    Projection probe(ctx, a);
    probe.bind_bias(a.bias);
  } catch (const std::runtime_error &error) {
    return Support::No(error.what());
  }
  known[cursor++ % known.size()] = key;
  return Support::Yes();
}

struct CambriconCnnlGemmBias {
  static void publish(sdk::Registry &registry);
};

void CambriconCnnlGemmBias::publish(sdk::Registry &registry) {
  // A domain alone cannot participate when no primary exists.
  // Let the assembly resolve this opt-in primary without overriding
  // pinned policies. The scalar BANG implementation is explicit.
  registry.add_primary<Op>(sdk::Registry::limit_bindings<Op>({
      "cambricon.cnnl.addmm.bias", Op::hash, supports,
      [](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<Projection>(ctx, a);
      }, Device::Type::kCambricon}));
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, CambriconCnnlGemmBias)
