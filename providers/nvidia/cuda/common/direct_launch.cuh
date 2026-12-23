#pragma once
#include <infini/ops/provider_sdk.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "../plan_metadata.h"

namespace infini::ops::nvidia::direct_launch {
template<class T> const T *in(const Tensor &t) { return static_cast<const T *>(t.data()); }
template<class T> T *out(const Tensor &t) { return const_cast<T *>(in<T>(t)); }

template<bool Reduced = false, class Run>
void dispatch(DataType dtype, Run run) {
  switch (dtype) {
  case DataType::kFloat16: return run(__half{});
  case DataType::kBFloat16: return run(__nv_bfloat16{});
  case DataType::kFloat32:
    if constexpr (!Reduced) return run(float{});
    break;
  default: break;
  }
  throw std::invalid_argument("unsupported direct launch dtype");
}

inline void check_status() {
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline Support current(const Context &ctx) {
  if (ctx.device.type() != Device::Type::kNvidia)
    return Support::No("expected a CUDA device");
  auto checked = [](CUresult result, const char *api) {
    if (result != CUDA_SUCCESS)
      throw std::runtime_error(std::string(api) + " failed: " + std::to_string(result));
  };
  CUcontext owner = nullptr;
  checked(cuCtxGetCurrent(&owner), "cuCtxGetCurrent");
  if (!owner) return Support::No("no current CUDA context");
  const auto stream = static_cast<CUstream>(ctx.stream);
  if (stream && stream != CU_STREAM_LEGACY && stream != CU_STREAM_PER_THREAD) {
    CUcontext actual = nullptr;
    checked(cuStreamGetCtx(stream, &actual), "cuStreamGetCtx");
    if (actual != owner) return Support::No("stream belongs to a different CUDA context");
  }
  CUdevice ordinal = -1;
  checked(cuCtxGetDevice(&ordinal), "cuCtxGetDevice");
  if (ordinal < 0 || static_cast<size_t>(ordinal) != ctx.device.index())
    return Support::No("device differs from the current CUDA context");
  return Support::Yes();
}

// Stateless launchers only. Recheck native stream ownership on rebind and
// never retain a tensor address, stream or borrowed workspace in the plan.
template<class Op, class Launcher>
class Plan final : public sdk::Kernel<Op> {
  size_t scratch_;
public:
  explicit Plan(size_t bytes) : scratch_(bytes) {}
  size_t workspace_size_in_bytes() const override { return scratch_; }
  bool capture_safe() const override { return true; }
  // Provider::supports already checks the current context on every Plan run.

  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &c) override {
    check_status();
    Launcher::launch(static_cast<cudaStream_t>(ctx.stream), a, c, ctx.workspace);
    check_status();
  }
};

template<class Op, class Launcher>
void install(sdk::Registry &registry, const char *id) {
  constexpr auto device = Device::Type::kNvidia;
  registry.add<Op>({id, Op::hash,
    [](const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &c) {
      auto ok = current(ctx);
      return ok ? Launcher::supports(a, c) : ok;
    },
    [](const Context &, const typename Op::Args &a, const typename Op::Attrs &) {
      return std::make_unique<Plan<Op, Launcher>>(Launcher::bytes(a));
    }, device});
  registry.set_default<Op>(device, id);
}
} // namespace infini::ops::nvidia::direct_launch
