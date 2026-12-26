#ifdef INFINIOPS_NVIDIA_GATED_ROWS_ONLINE
#include <infini/ops/online.h>
#endif
#include "../common/active_stream.h"
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {
using namespace infini::ops;
using Forward = contracts::GatedActivation;
using Backward = contracts::GatedActivationBackward;
using BF = __nv_bfloat16;
using Index = std::size_t;
constexpr auto device = Device::Type::kNvidia;
constexpr unsigned threads = 256;

template<int N> struct alignas(N * sizeof(BF)) Pack {
  BF data[N];
};

struct View {
  BF *ptr = nullptr;
  Index row = 0, col = 0;

  View() = default;
  explicit View(const Tensor &t)
      : ptr(static_cast<BF *>(const_cast<void *>(t.data()))),
        row(Index(t.stride(0))), col(Index(t.stride(1))) {}

  template<int N> __device__ Pack<N> load(Index r, Index c) const {
    return *reinterpret_cast<const Pack<N> *>(ptr + r * row + c * col);
  }
  template<int N> __device__ void store(Index r, Index c, const Pack<N> &p) const {
    *reinterpret_cast<Pack<N> *>(ptr + r * row + c * col) = p;
  }
};

struct Views {
  View gate, up, dy, out, dup;
};

// Match the two native CUDA chains, including their FP32 operation order.
// SiLU forward uses the pinned reciprocal, backward uses expf. GELU
// backward groups the cubic differently and guards finite square overflow.
template<bool Gelu, bool Grad>
__device__ void point(float x, float u, float dy, BF &out, BF &dup) {
  constexpr float scale = 0.7978845608028654f, k = 0.044715f;
  float a;
  if constexpr (Gelu)
    a = 0.5f * x * (1.f + tanhf(scale * (x + k * x * x * x)));
  else
    a = __fmul_rn(x, __frcp_rn(__fadd_rn(1.f, __expf(-x))));

  const float saved = float(__float2bfloat16_rn(a));
  if constexpr (!Grad) {
    out = __float2bfloat16_rn(saved * u);
  } else {
    dup = __float2bfloat16_rn(dy * saved);
    const float da = float(__float2bfloat16_rn(dy * u));
    if constexpr (Gelu) {
      const float xx = x * x;
      const float t = tanhf(scale * (x + k * x * xx));
      float derivative = 0.5f * (1.f + t);
      if (!(isfinite(x) && isinf(xx)))
        derivative += 0.5f * x * (1.f - t * t) * scale * (1.f + 3.f * k * xx);
      out = __float2bfloat16_rn(da * derivative);
    } else {
      const float sig = 1.f / (1.f + expf(-x));
      out = __float2bfloat16_rn(da * sig * (1.f + x * (1.f - sig)));
    }
  }
}

template<bool Gelu, bool Grad, int N>
__device__ __forceinline__ void apply(const Views &v, Index r, Index c) {
  const auto x = v.gate.load<N>(r, c);
  const auto u = v.up.load<N>(r, c);
  Pack<N> dy, out, dup;
  if constexpr (Grad) dy = v.dy.load<N>(r, c);
#pragma unroll
  for (int j = 0; j < N; ++j)
    point<Gelu, Grad>(float(x.data[j]), float(u.data[j]), Grad ? float(dy.data[j]) : 0.f,
                      out.data[j], dup.data[j]);
  v.out.store(r, c, out);
  if constexpr (Grad) v.dup.store(r, c, dup);
}

// A block stays within one physical row. Balance the final short tile
// across blocks in whole warps without dividing per element.
template<bool Gelu, bool Grad, int N>
__global__ void sliced(Views v, unsigned width) {
  const unsigned c = (blockIdx.x * blockDim.x + threadIdx.x) * N;
  if (c >= width) return;
  v.gate.col = v.up.col = v.dy.col = v.out.col = v.dup.col = 1;
  apply<Gelu, Grad, N>(v, blockIdx.y, c);
}

template<bool Gelu, bool Grad, int N>
void launch_rows(cudaStream_t stream, Views v, unsigned rows, unsigned width) {
  const unsigned vectors = width / N;
  const unsigned blocks = 1 + (vectors - 1) / threads;
  const unsigned warps = 1 + (vectors - 1) / (blocks * 32);
  sliced<Gelu, Grad, N><<<dim3(blocks, rows), warps * 32, 0, stream>>>(v, width);
}

template<bool Gelu, bool Grad, int N, bool Flat>
__global__ void gated(Views v, Index count, Index width) {
  if constexpr (Flat) {
    v.gate.col = v.up.col = v.dy.col = v.out.col = v.dup.col = 1;
  }
  for (Index i = (Index(blockIdx.x) * blockDim.x + threadIdx.x) * N;
       i < count; i += Index(gridDim.x) * blockDim.x * N) {
    const Index r = Flat ? 0 : i / width;
    const Index c = Flat ? i : i - r * width;
    apply<Gelu, Grad, N>(v, r, c);
  }
}

template<bool Gelu, bool Grad, int N, bool Flat>
void launch(cudaStream_t stream, Views v, Index count, Index width) {
  const auto blocks = unsigned(std::min<Index>(65535, 1 + (count - 1) / (N * threads)));
  gated<Gelu, Grad, N, Flat><<<blocks, threads, 0, stream>>>(v, count, width);
}

template<bool Gelu, bool Grad, bool Rows>
void submit(cudaStream_t stream, Views v, Index rows, Index width) {
  const auto count = rows * width;
  // Recheck actual bindings on every submission, including offset slices.
  constexpr int lanes = 4;
  // A pack may cross a logical row only when every view is dense.
  bool flat = true, unit = true, packed = true, whole_rows = width % lanes == 0;
  for (auto p : {v.gate, v.up, v.dy, v.out, v.dup}) {
    if (!p.ptr) continue;
    flat &= p.col == 1 && p.row == width;
    whole_rows &= p.row % lanes == 0;
    unit &= p.col == 1;
    packed &= p.col == 1 &&
              reinterpret_cast<std::uintptr_t>(p.ptr) % alignof(Pack<lanes>) == 0;
  }
  // Retain dense and arbitrary-stride launches, including large grids.
  // On aligned GELU forward the existing vector kernel avoids a
  // regression on adjacent row counts. Scalar tails still use tiles.
  const bool keep_vector = Gelu && !Grad && packed && whole_rows;
  if (Rows && !flat && unit && !keep_vector && width <= INT32_MAX && rows <= 65535) {
    if (packed && whole_rows) launch_rows<Gelu, Grad, lanes>(stream, v, unsigned(rows), unsigned(width));
    else launch_rows<Gelu, Grad, 1>(stream, v, unsigned(rows), unsigned(width));
  } else if (packed && flat && count % lanes == 0) launch<Gelu, Grad, lanes, true>(stream, v, count, width);
  else if (packed && whole_rows) launch<Gelu, Grad, lanes, false>(stream, v, count, width);
  else if (flat) launch<Gelu, Grad, 1, true>(stream, v, count, width);
  else launch<Gelu, Grad, 1, false>(stream, v, count, width);
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class Op, bool Rows> class Plan final : public sdk::Implementation<Op> {
  void *stream_;
public:
  explicit Plan(const Context &ctx) : stream_(ctx.stream) {}
  Support binding_support(const Context &ctx) const override {
    return ctx.stream == stream_ ? Support::Yes() : Support::No("gated activation stream changed");
  }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &attr) override {
    constexpr bool grad = std::is_same_v<Op, Backward>;
    Views v;
    v.gate = View(a.gate);
    v.up = View(a.up);
    if constexpr (grad) {
      v.dy = View(a.dy);
      v.out = View(a.dgate);
      v.dup = View(a.dup);
    } else {
      v.out = View(a.y);
    }
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (attr.act) submit<true, grad, Rows>(stream, v, a.gate.size(0), a.gate.size(1));
    else submit<false, grad, Rows>(stream, v, a.gate.size(0), a.gate.size(1));
  }
};

template<class Op, bool Rows = false> void add(sdk::Registry &registry, const std::string &id) {
  auto support = [](const Context &ctx, const typename Op::Args &, const typename Op::Attrs &) {
    return nvidia::owns_stream(ctx) ? Support::Yes()
        : Support::No("gated activation requires a stream on the current NVIDIA device");
  };
  auto prepare = [](const Context &ctx, const typename Op::Args &, const typename Op::Attrs &) {
    return std::make_unique<Plan<Op, Rows>>(ctx);
  };
  if constexpr (Rows) {
#ifdef INFINIOPS_NVIDIA_GATED_ROWS_ONLINE
    sdk::Provider<Op> candidate{id, Op::hash, support, prepare, device};
    registry.add_challenger<Op>(std::move(candidate),
        [](const sdk::Registry &r, const Context &ctx, const typename Op::Args &a,
           const typename Op::Attrs &v, const std::vector<std::string> &ids) {
          // Only the same staged CUDA implementation was qualified as the baseline.
          constexpr auto base = std::is_same_v<Op, Forward> ? "nvidia.cuda.gated_activation"
                                                             : "nvidia.cuda.gated_activation_backward";
          return r.has_default(Op::key, device) && r.default_id<Op>(device) == base &&
                 sdk::online::dispatch<Op>(r, ctx, a, v, ids);
        });
#else
    registry.add_variant<Op>({id, Op::hash, support, prepare, device});
#endif
  } else {
    registry.add<Op>({id, Op::hash, support, prepare, device});
  }
}

struct nvidia_cuda_gated_activation final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_gated_activation::publish(sdk::Registry &registry) {
  add<Forward>(registry, "nvidia.cuda.gated_activation");
  add<Backward>(registry, "nvidia.cuda.gated_activation_backward");
  add<Forward, true>(registry, "nvidia.cuda.gated_activation.rows");
  add<Backward, true>(registry, "nvidia.cuda.gated_activation_backward.rows");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_gated_activation)
