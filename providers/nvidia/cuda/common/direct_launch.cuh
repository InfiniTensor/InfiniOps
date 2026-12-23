#pragma once
#include <infini/ops/provider_sdk.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <type_traits>
#include "checked_context.cuh"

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
  CUcontext owner = nullptr;
  return checked_context(ctx, owner);
}

// Stateless launchers only. Recheck native stream ownership on rebind and
// never retain a tensor address, stream or borrowed workspace in the plan.
template<class Op, class Launcher>
class Plan final : public sdk::Implementation<Op> {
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
