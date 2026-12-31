#pragma once
#include <infini/ops/online.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::fi {
inline void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

// FlashInfer's C++ entry points use mutable pointer types even for inputs.
// Only storage declared writable by the contract is passed as a destination.
template <class T> T *ptr(const Tensor &t) {
  return static_cast<T *>(const_cast<void *>(t.data()));
}

// Optional scratch is always supplied by the InfiniOps caller. Plans hold
// only the required byte count. Never retain a workspace address or stream.
template <class K, class = void> struct Scratch {
  static constexpr bool enabled = false;
  static std::size_t bytes(const typename K::Op::Args &) { return 0; }
};
template <class K> struct Scratch<K, std::void_t<decltype(K::workspace_bytes)>> {
  static constexpr bool enabled = true;
  static std::size_t bytes(const typename K::Op::Args &a) { return K::workspace_bytes(a); }
};

template <class Kernel> struct Execution final : sdk::Implementation<typename Kernel::Op> {
  using Op = typename Kernel::Op;
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;

  Execution(const Context &, const Args &a, const Attrs &) : bytes_(Scratch<Kernel>::bytes(a)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  static bool separate(const Context &ctx, const Args &a, std::size_t n) {
    if (!n || !ctx.workspace)
      return true;
    const auto w = reinterpret_cast<std::uintptr_t>(ctx.workspace);
    bool ok = w % 16 == 0;
    Op::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      const auto p = reinterpret_cast<std::uintptr_t>(t.data());
      ok = ok && (p >= w ? p - w >= n : w - p >= t.numel() * t.element_size());
    });
    return ok;
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    int current = -1;
    if (ctx.device.type() != Device::Type::kNvidia || cudaGetDevice(&current) != cudaSuccess ||
        current != ctx.device.index())
      return Support::No("FlashInfer requires its current NVIDIA device");
    // Some kernel variants compute flattened offsets in 32 bits.
    bool valid = true;
    Op::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      valid = valid && t.IsContiguous() && t.numel() > 0 && t.numel() <= INT_MAX &&
              reinterpret_cast<std::uintptr_t>(t.data()) % 16 == 0;
    });
    if (!valid)
      return Support::No("FlashInfer requires nonempty, 16-byte aligned dense tensors and int32 indexing");
    const auto type = Kernel::dtype(a);
    if (type != DataType::kFloat16 && type != DataType::kBFloat16 && type != DataType::kFloat32 &&
        !(Scratch<Kernel>::enabled && type == DataType::kBool))
      return Support::No("unsupported FlashInfer input type");
    if (!separate(ctx, a, Scratch<Kernel>::bytes(a)))
      return Support::No("FlashInfer scratch must be disjoint and 16-byte aligned");
    return Kernel::accepts(a, v);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if constexpr (Scratch<Kernel>::enabled) {
      if (bytes_ != Scratch<Kernel>::bytes(a) || (bytes_ && !ctx.workspace) ||
          ctx.workspace_size_in_bytes < bytes_ || !separate(ctx, a, bytes_))
        throw std::invalid_argument("invalid FlashInfer workspace");
      return Kernel::launch(stream, a, v, ctx.workspace, bytes_);
    } else switch (Kernel::dtype(a)) {
    case DataType::kFloat16: return Kernel::template launch<half>(stream, a, v);
    case DataType::kBFloat16: return Kernel::template launch<__nv_bfloat16>(stream, a, v);
    case DataType::kFloat32: return Kernel::template launch<float>(stream, a, v);
    default: throw std::invalid_argument("unsupported FlashInfer dtype");
    }
  }

private:
  std::size_t bytes_;
};

template <class Kernel> void install(sdk::Registry &r, const char *id) {
  using Op = typename Kernel::Op;
  constexpr auto device = Device::Type::kNvidia;
  auto p = sdk::source::make_provider<Execution<Kernel>>(id);
  p.device = device;
  if (!r.has_implementation<Op>(device))
    return r.add<Op>(std::move(p));
  if constexpr (Kernel::pure)
    r.add_challenger(std::move(p), sdk::online::dispatch<Op>);
  else
    r.add_variant(std::move(p));
}
} // namespace infini::ops::fi
