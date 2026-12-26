#include <infini/ops/contracts/lora_linear.h>
#include <infini/ops/contracts/lora_linear_backward.h>

#include "../gemm/handle_policy.h"
#include "../gemm/submission.h"
#include "rank8.cuh"

#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Forward = contracts::LoraLinear;
using Backward = contracts::LoraLinearBackward;

struct Blas {
  using BlasHandle = cublasHandle_t;
  static constexpr auto kSuccess = cudaSuccess;
  static constexpr auto GetDevice = cudaGetDevice;
  static constexpr auto SetDevice = cudaSetDevice;
  static constexpr auto BlasCreate = cublasCreate;
  static constexpr auto BlasDestroy = cublasDestroy;
};

// A thread-local handle outlives a borrowed stream. Leaving the stream
// installed makes DTK query a destroyed context on the next invocation.
class StreamBinding {
  cublasHandle_t handle_;
public:
  StreamBinding(cublasHandle_t handle, cudaStream_t stream) : handle_(handle) {
    hygon::GemmSubmission::bind_stream(handle_, stream);
  }
  ~StreamBinding() {
    if (cublasSetStream(handle_, nullptr) != CUBLAS_STATUS_SUCCESS)
      std::fprintf(stderr, "Hygon LoRA failed to detach the borrowed BLAS stream\n");
  }
  StreamBinding(const StreamBinding &) = delete;
  StreamBinding &operator=(const StreamBinding &) = delete;
};

BF *data(const Tensor &v) { return static_cast<BF *>(const_cast<void *>(v.data())); }
bool packed(const Tensor &v) { return reinterpret_cast<std::uintptr_t>(v.data()) % 16 == 0; }

void check_launch() {
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Mirror common/gpu/gemm.h. Crossing the native domain threshold changes
// the reduction order, including for the eight-term input gradient.
constexpr std::size_t small = 1u << 24;

template<class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  const auto t = a.x.size(0), h = a.w.size(0), f = a.x.size(1);
  if (a.a.size(0) != 8 || t > 2048 || f > 32768 || h > 32768 || f % 8 || h % 8 ||
      t * h * f <= small || (f == 1152 && h == 3456))
    return Support::No("Hygon LoRA requires a dense BLAS base and rank eight");
  // For larger contractions preserve DTK's MMAC order only on qualified
  // projections. The scalar domain keeps its own increasing-K accumulator.
  if ((t * f * 8 > small || t * h * 8 > small) &&
      !((f == 10240 && h == 2560 && t >= 256 && t <= 384) ||
        (f == 11008 && h == 4096 && t >= 640 && t <= 768)))
    return Support::No("Unqualified Hygon LoRA library projection");
  bool dense = true;
  Op::visit_tensors(a, [&](const char *, const Tensor &v, auto) {
    dense = dense && v.stride(1) == 1 && v.stride(0) == Tensor::Stride(v.size(1)) &&
            reinterpret_cast<std::uintptr_t>(v.data()) % alignof(BF) == 0;
  });
  if (!dense) return Support::No("Hygon LoRA requires dense BF16 matrices");
  int current = -1, owner = -1;
  if (ctx.device.type() != Device::Type::kHygon || cudaGetDevice(&current) != cudaSuccess ||
      current != ctx.device.index() || !ctx.stream ||
      hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != current)
    return Support::No("Hygon LoRA requires an explicit stream on the active device");
  cudaDeviceProp props{};
  if (cudaGetDeviceProperties(&props, current) != cudaSuccess || props.warpSize != 64)
    return Support::No("Hygon LoRA requires wave64");
  const auto arch = std::strstr(props.name, "gfx936");
  if (!arch || (arch[6] && arch[6] != ':'))
    return Support::No("Hygon LoRA requires gfx936");
  return Support::Yes();
}

template<class Op>
class Plan final : public sdk::Implementation<Op> {
  const int t, f, h;
  const bool small_f, small_h;
  std::size_t bytes = 0;

  static void mm(cublasHandle_t handle, const Tensor &left, const Tensor &right,
                 const Tensor &out, bool ta, bool tb) {
    const size_t groups = out.size(0) / 64;
    // Batch only the qualified frozen projections. Changing the vendor
    // batch dimension on other shapes can change the reduction order.
    const auto rows = out.size(0);
    const auto f = tb ? left.size(1) : out.size(1);
    const auto h = tb ? out.size(1) : left.size(1);
    if (!ta && ((f == 10240 && h == 2560 && rows >= 256 && rows <= 384) ||
                (f == 11008 && h == 4096 && rows >= 640 && rows <= 768))) {
      const auto view = [&](const Tensor &x, bool tail) {
        size_t width = x.size(1);
        auto ptr = data(x);
        if (tail)
          return Tensor(ptr + groups * 64 * width, {x.size(0) % 64, width}, x.dtype(), x.device());
        return Tensor(ptr, {groups, 64, width}, x.dtype(), x.device());
      };
      auto a = view(left, false), y = view(out, false);
      hygon::GemmSubmission(a, right, y, false).run(handle, a, right, y, false, tb, 1.f, 0.f);
      if (out.size(0) % 64)
        mm(handle, view(left, true), right, view(out, true), false, tb);
      return;
    }
    hygon::GemmSubmission(left, right, out, ta).run(handle, left, right, out, ta, tb, 1.f, 0.f);
  }

public:
  explicit Plan(const typename Op::Args &a)
      : t(a.x.size(0)), f(a.x.size(1)), h(a.w.size(0)),
        small_f(t * f * 8 <= small), small_h(t * h * 8 <= small) {
    if constexpr (std::is_same_v<Op, Backward>) {
      // Large H uses BLAS for dZ and dB. Only this path materializes dU.
      bytes = sizeof(BF) * t * (8 + (small_h ? 0 : h));
    }
  }

  std::size_t workspace_size_in_bytes() const override { return bytes; }

  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &v) override {
    if (bytes) {
      const auto p = reinterpret_cast<std::uintptr_t>(ctx.workspace);
      if (p % 16 || p > std::numeric_limits<std::uintptr_t>::max() - bytes)
        throw std::invalid_argument("Hygon LoRA requires aligned workspace");
      Op::visit_tensors(a, [&](const char *, const Tensor &m, auto) {
        const auto q = reinterpret_cast<std::uintptr_t>(m.data());
        if (p < q + sizeof(BF) * m.numel() && q < p + bytes)
          throw std::invalid_argument("Hygon LoRA workspace overlaps a tensor");
      });
    }
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    static thread_local hygon::GemmHandlePool<Blas> handles;
    const auto handle = handles.get(ctx.device.index());
    StreamBinding binding(handle, stream);
    auto *scratch = static_cast<BF *>(ctx.workspace);
    const auto temp = [&](BF *ptr, int width) {
      return Tensor(ptr, {std::size_t(t), std::size_t(width)}, DataType::kBFloat16, ctx.device);
    };
    if constexpr (std::is_same_v<Op, Forward>) {
      mm(handle, a.x, a.w, a.y, false, true);
      if (!small_f) {
        mm(handle, a.x, a.a, a.z, false, true);
      } else {
        if (packed(a.x) && packed(a.a))
          down<true><<<t, 8, 0, stream>>>(data(a.x), data(a.a), data(a.z), f);
        else
          down<false><<<t, 8, 0, stream>>>(data(a.x), data(a.a), data(a.z), f);
        check_launch();
      }
      if (small_h) {
        const dim3 grid((h + 127) / 128, (t + 3) / 4);
        if (packed(a.z) && packed(a.b0))
          residual<true><<<grid, 128, 0, stream>>>(data(a.z), data(a.b0), data(a.y), t, h, v.scale);
        else
          residual<false><<<grid, 128, 0, stream>>>(data(a.z), data(a.b0), data(a.y), t, h, v.scale);
      } else {
        update<false><<<dim3(h / 64, (t + 15) / 16), 256, 0, stream>>>(
            data(a.z), data(a.b0), data(a.y), t, h, v.scale);
      }
      check_launch();
    } else {
      auto *buffer = scratch + 8 * t;
      const auto dz = temp(scratch, 8);
      if (a.dx) mm(handle, a.dy, a.w, *a.dx, false, false);
      if (small_h) {
        const int blocks = t + (h + 63) / 64;
        if (packed(a.dy))
          gradients<true><<<blocks, 64, 0, stream>>>(
              data(a.dy), data(a.b0), data(a.z), scratch, data(a.db0), t, h, v.scale);
        else
          gradients<false><<<blocks, 64, 0, stream>>>(
              data(a.dy), data(a.b0), data(a.z), scratch, data(a.db0), t, h, v.scale);
        check_launch();
      } else {
        scale_gradient<<<(t * h + 255) / 256, 256, 0, stream>>>(data(a.dy), buffer, t * h, v.scale);
        check_launch();
        const auto du = temp(buffer, h);
        mm(handle, du, a.b0, dz, false, false);
        mm(handle, du, a.z, a.db0, true, false);
      }
      if (small_f) {
        gradient_a<<<dim3((f + 127) / 128, 8), 128, 0, stream>>>(scratch, data(a.x), data(a.da), t, f);
        check_launch();
      } else {
        mm(handle, dz, a.x, a.da, true, false);
      }
      if (!a.dx) return;
      if (small_f) {
        const dim3 grid((f + 255) / 256, (t + 3) / 4);
        const auto address = reinterpret_cast<std::uintptr_t>(data(a.a)) |
                             reinterpret_cast<std::uintptr_t>(data(*a.dx));
        if (address % 4 == 0)
          input_gradient<true><<<grid, 128, 0, stream>>>(scratch, data(a.a), data(*a.dx), t, f);
        else
          input_gradient<false><<<grid, 128, 0, stream>>>(scratch, data(a.a), data(*a.dx), t, f);
      } else {
        update<true><<<dim3(f / 64, (t + 15) / 16), 256, 0, stream>>>(
            scratch, data(a.a), data(*a.dx), t, f, 1.f);
      }
      check_launch();
    }
  }
};

template<class Op>
void publish_rank8(sdk::Registry &registry) {
  registry.add_variant<Op>({
      std::string("hygon.dtk.rank8.") + Op::key, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &a, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>(a);
      }, Device::Type::kHygon});
}

struct HygonLora {
  static void publish(sdk::Registry &registry);
};

void HygonLora::publish(sdk::Registry &registry) {
  publish_rank8<Forward>(registry);
  publish_rank8<Backward>(registry);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, HygonLora)
