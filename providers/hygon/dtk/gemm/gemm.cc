#include "policy.h"
#include "submission.h"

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

class GemmPlan final : public sdk::Implementation<Contract> {
public:
  GemmPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : transpose_a_(attrs.trans_a.value_or(0)), transpose_b_(attrs.trans_b.value_or(0)),
        submission_(args.a, args.b, args.y, transpose_a_), owner_(context.device.index()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    static thread_local hygon::GemmHandlePool<Blas> handles;
    const auto handle = handles.get(owner_);
    submission_.bind_stream(handle, static_cast<cudaStream_t>(context.stream));
    submission_.run(handle, args.a, args.b, args.y, transpose_a_, transpose_b_,
                    attrs.alpha.value_or(1.f), 0.f);
  }

private:
  bool transpose_a_, transpose_b_;
  hygon::GemmSubmission submission_;
  int owner_;
};

struct hygon_dtk_gemm final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_gemm::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.gemm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
          return Support::No("GEMM implementation only qualifies the default reduction policy");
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
