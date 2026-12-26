#include "policy.h"
#include "submission.h"
#ifdef INFINIOPS_GEMM_GFX936
#include "qkv.cuh"
#ifdef INFINIOPS_HYGON_SQUARE_BLAS
#include "square.h"
#endif

// DTK CUDA compatibility headers conflict with the native HIP headers.
extern "C" int hipStreamGetDevice(void *, int *);
#endif

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kHygon;

struct Blas {
  using BlasHandle = cublasHandle_t;
  static constexpr auto kSuccess = cudaSuccess;
  static constexpr auto GetDevice = cudaGetDevice;
  static constexpr auto SetDevice = cudaSetDevice;
  static constexpr auto BlasCreate = cublasCreate;
  static constexpr auto BlasDestroy = cublasDestroy;
};

#ifdef INFINIOPS_HYGON_NARROW_BLAS
// Allowing reduced precision does not require using it.
// For these small BF16 projections keep the normal DTK FP32 accumulation.
// Otherwise the generic strided provider would handle the permissive call.
bool is_narrow_projection(const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto &a = args.a, &b = args.b, &y = args.y;
  if (y.dtype() != DataType::kBFloat16 || y.ndim() != 2 || a.ndim() != 2 ||
      b.ndim() != 2 || attrs.trans_a.value_or(0) || attrs.alpha.value_or(1.f) != 1.f)
    return false;
  const auto m = y.size(0), k = a.size(1), n = y.size(1);
  if (m < 64 || m > 256 || a.stride(0) != Tensor::Stride(k) || a.stride(1) != 1 ||
      y.stride(0) != Tensor::Stride(n) || y.stride(1) != 1)
    return false;
  const int inner = attrs.trans_b.value_or(0) ? 1 : 0;
  const bool tn = b.stride(inner) == 1 && b.stride(1 - inner) == Tensor::Stride(k);
  if (k == 1024 && n == 8) {
    // Input gradients multiply a compact, untransposed weight. Both
    // views use the same guarded DTK submission without repacking.
    const bool nn = b.stride(inner) == Tensor::Stride(n) && b.stride(1 - inner) == 1;
    return tn || nn;
  }
  return tn && ((k == 3584 && n == 8) || (k == 1024 && n == 16));
}

#endif

class GemmPlan final : public sdk::Implementation<Contract> {
public:
  GemmPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : transpose_a_(attrs.trans_a.value_or(0)), transpose_b_(attrs.trans_b.value_or(0)),
        submission_(args.a, args.b, args.y, transpose_a_), owner_(context.device.index()) {
#ifdef INFINIOPS_GEMM_GFX936
    qkv_ = hygon::can_use_qkv(args, attrs, owner_);
#ifdef INFINIOPS_HYGON_SQUARE_BLAS
    square_ = hygon::can_use_square(args, attrs, owner_);
#endif
#endif
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
#ifdef INFINIOPS_GEMM_GFX936
    // Plans can be rebound to different buffers and streams.
    if (qkv_ && hygon::qkv_aligned(args)) {
      int current = -1;
      if (Blas::GetDevice(&current) != Blas::kSuccess || current != owner_)
        throw std::invalid_argument("GEMM requires its owning device");
      int stream_owner = -1;
      if (context.stream &&
          (hipStreamGetDevice(context.stream, &stream_owner) != 0 || stream_owner != owner_))
        throw std::invalid_argument("QKV GEMM requires a stream on the owning device");
      hygon::launch_qkv(args, static_cast<cudaStream_t>(context.stream));
      return;
    }
#endif
    static thread_local hygon::GemmHandlePool<Blas> handles;
    const auto handle = handles.get(owner_);
#ifdef INFINIOPS_HYGON_SQUARE_BLAS
    if (square_) {
      int stream_owner = -1;
      if (context.stream &&
          (hipStreamGetDevice(context.stream, &stream_owner) || stream_owner != owner_))
        throw std::invalid_argument("Square GEMM requires a stream on the owning device");
    }
#endif
    submission_.bind_stream(handle, static_cast<cudaStream_t>(context.stream));
#ifdef INFINIOPS_HYGON_SQUARE_BLAS
    if (square_ && hygon::square_bindings(args))
      return hygon::submit_square(handle, args, static_cast<cudaStream_t>(context.stream));
#endif
    submission_.run(handle, args.a, args.b, args.y, transpose_a_, transpose_b_,
                    attrs.alpha.value_or(1.f), 0.f);
  }

private:
  bool transpose_a_, transpose_b_;
  hygon::GemmSubmission submission_;
  int owner_;
#ifdef INFINIOPS_GEMM_GFX936
  bool qkv_;
#ifdef INFINIOPS_HYGON_SQUARE_BLAS
  bool square_;
#endif
#endif
};

struct hygon_dtk_gemm final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_gemm::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.gemm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (!attrs.allow_split_k)
          return Support::No("DTK GEMM requires split-K permission");
        if (attrs.allow_reduced_precision_reduction) {
#ifdef INFINIOPS_HYGON_NARROW_BLAS
          if (!is_narrow_projection(args, attrs))
#endif
            return Support::No("DTK GEMM does not qualify this reduction policy");
        }
        int current = -1;
        if (Blas::GetDevice(&current) != Blas::kSuccess)
          current = -1;
        return hygon::qualify_gemm(context, args, current);
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<GemmPlan>(context, args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gemm)
