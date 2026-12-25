#include "native/cuda/metax/ops/gemm/mcblas.h"
#include "../../../../../../providers/common/cuda_style/gemm/layout.h"
#include <infini/ops/compat/generated.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.gemm.0";
using Backend = Blas<device>;
using Native = Operator<Gemm, device>;

struct ContextIdentity {
  mcCtx_t context{};
  unsigned long long id{};

  bool operator==(const ContextIdentity &other) const {
    return context == other.context && id == other.id;
  }
};

ContextIdentity current_context() {
  ContextIdentity result;
  if (mcCtxGetCurrent(&result.context) != mcSuccess || !result.context ||
      mcCtxGetId(result.context, &result.id) != mcSuccess)
    return {};
  return result;
}

class PrimaryGemmHandle {
public:
  PrimaryGemmHandle(int ordinal, ContextIdentity owner)
      : ordinal_(ordinal), owner_(owner) {
    mcCtx_t primary{};
    if (mcDevicePrimaryCtxRetain(&primary, ordinal_) != mcSuccess)
      throw std::runtime_error("retaining MetaX GEMM primary context failed");
    if (primary != owner_.context || !(current_context() == owner_)) {
      check_cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release unused context");
      throw std::invalid_argument("MetaX GEMM requires the active primary context");
    }
    const auto status = Backend::BlasCreate(&handle_);
    if (status != MCBLAS_STATUS_SUCCESS || !handle_) {
      if (handle_)
        check_cleanup(Backend::BlasDestroy(handle_), "clean up failed creation");
      check_cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release context");
      throw std::runtime_error("creating MetaX GEMM handle failed: " +
                               std::to_string(status));
    }
  }

  PrimaryGemmHandle(const PrimaryGemmHandle &) = delete;
  PrimaryGemmHandle &operator=(const PrimaryGemmHandle &) = delete;

  ~PrimaryGemmHandle() noexcept {
    unsigned long long id = 0;
    if (mcCtxGetId(owner_.context, &id) == mcSuccess && id == owner_.id)
      destroy_handle();
    check_cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release context");
  }

  ContextIdentity owner() const { return owner_; }
  Backend::BlasHandle handle() const { return handle_; }

private:
  void destroy_handle() noexcept {
    const bool switch_context = !(current_context() == owner_);
    if (switch_context &&
        !check_cleanup(mcCtxPushCurrent(owner_.context), "enter owning context"))
      return;
    check_cleanup(Backend::BlasDestroy(handle_), "destroy handle");
    if (switch_context) {
      mcCtx_t removed{};
      check_cleanup(mcCtxPopCurrent(&removed), "restore caller context");
    }
  }

  template <class Status>
  static bool check_cleanup(Status status, const char *operation) noexcept {
    if (status == 0)
      return true;
    std::fprintf(stderr, "InfiniOps MetaX GEMM: %s failed (%d)\n", operation,
                 static_cast<int>(status));
    return false;
  }

  int ordinal_;
  ContextIdentity owner_;
  Backend::BlasHandle handle_{};
};

auto &worker_handles() {
  // mcblasDestroy waits for queued work. Keep the handle across immediate
  // calls, and retain the runtime-owned primary context for its lifetime.
  static thread_local std::map<int, PrimaryGemmHandle> handles;
  return handles;
}

bool is_active_primary(int ordinal, ContextIdentity active) {
  const auto &handles = worker_handles();
  if (const auto found = handles.find(ordinal);
      found != handles.end() && found->second.owner() == active)
    return true;
  unsigned int flags = 0;
  int is_active = 0;
  if (mcDevicePrimaryCtxGetState(ordinal, &flags, &is_active) != mcSuccess ||
      !is_active)
    return false;
  mcCtx_t primary{};
  if (mcDevicePrimaryCtxRetain(&primary, ordinal) != mcSuccess)
    return false;
  const auto released = mcDevicePrimaryCtxRelease(ordinal);
  return released == mcSuccess && primary == active.context;
}

class TypedGemm final : public Native {
public:
  TypedGemm(Tensor a, Tensor b, std::optional<Tensor> c,
            std::optional<float> alpha, std::optional<float> beta,
            std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : Native(a, b, c, alpha, beta, trans_a, trans_b, y),
        ordinal_(a.device().index()), owner_(current_context()) {}

  bool capture_safe() const override { return false; }

protected:
  Backend::BlasHandle GetHandle() const override {
    if (!(current_context() == owner_))
      throw std::invalid_argument("MetaX GEMM requires its preparing native context");
    auto &handles = worker_handles();
    if (const auto found = handles.find(ordinal_);
        found != handles.end() && !(found->second.owner() == owner_))
      handles.erase(found);
    return handles.try_emplace(ordinal_, ordinal_, owner_).first->second.handle();
  }

private:
  int ordinal_;
  ContextIdentity owner_;
};

struct Mapping : compat::GemmCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &attrs) {
    if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
      return Support::No("legacy GEMM requires the default reduction policy");
    if (attrs.full_fp32)
      return Support::No("MetaX native GEMM uses the frozen precision policy");
    int current = -1;
    if (Backend::GetDevice(&current) != Backend::kSuccess ||
        current != context.device.index())
      return Support::No("MetaX GEMM requires its owning device");
    const auto native_context = current_context();
    if (!native_context.context)
      return Support::No("MetaX GEMM requires an active native context");
    if (context.stream) {
      mcCtx_t stream_context{};
      if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &stream_context) !=
              mcSuccess ||
          stream_context != native_context.context)
        return Support::No("MetaX GEMM requires a stream in the active native context");
    }
    if (!is_active_primary(current, native_context))
      return Support::No("MetaX GEMM supports the runtime primary context");
    return cuda_style::qualify_gemm_storage(args);
  }
};

struct metax_pilot_gemm final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_gemm::publish(sdk::Registry &registry) {
  compat::add_overload<Gemm, Native, compat::GemmOverload0>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Gemm, Native, compat::GemmOverload1>(
      registry, "Gemm", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<Gemm, TypedGemm, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_gemm)
