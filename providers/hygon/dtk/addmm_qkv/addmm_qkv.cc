#include "policy.h"
#include <infini/ops/contracts/addmm_qkv.h>
#include "../gemm/qkv.cuh"
#include "../gemm/handle_policy.h"
#include "../gemm/submission.h"

// DTK's CUDA compatibility headers conflict with the HIP headers.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::Addmm;
constexpr auto device = Device::Type::kHygon;
static_assert(alignof(hygon::QkvPack) == 16 && sizeof(__nv_bfloat16) == 2);

struct BiasStore {
  __nv_bfloat16 *out;
  const __nv_bfloat16 *bias;
  __device__ void operator()(int row, int col, float dot) const {
    // Match the BF16 materialization between Gemm and the row broadcast.
    const auto product = __float2bfloat16_rn(dot);
    out[row * 3456 + col] = __float2bfloat16_rn(__bfloat162float(product) + __bfloat162float(bias[col]));
  }
};

struct Blas {
  using BlasHandle = cublasHandle_t;
  static constexpr auto kSuccess = cudaSuccess;
  static constexpr auto GetDevice = cudaGetDevice;
  static constexpr auto SetDevice = cudaSetDevice;
  static constexpr auto BlasCreate = cublasCreate;
  static constexpr auto BlasDestroy = cublasDestroy;
};

__global__ void add_tail(__nv_bfloat16 *out, const __nv_bfloat16 *bias, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = __float2bfloat16_rn(__bfloat162float(out[i]) + __bfloat162float(bias[i % 3456]));
}

// The last 12 rows of M=396 use a different DTK reduction from the full
// tiles. Preserve that submission, including the intermediate BF16 store.
void tail(const Context &ctx, const Contract::Args &a, BiasStore store, int first) {
  static thread_local hygon::GemmHandlePool<Blas> handles;
  const auto handle = handles.get(ctx.device.index());
  const auto stream = static_cast<cudaStream_t>(ctx.stream);
  hygon::GemmSubmission::bind_stream(handle, stream);
  const auto n = a.out.size(0) - first;
  const auto *x = static_cast<const __nv_bfloat16 *>(a.input.data()) + first * 1152;
  auto *y = store.out + first * 3456;
  const Tensor lhs(const_cast<__nv_bfloat16 *>(x), {n, 1152}, a.input.dtype(), ctx.device);
  const Tensor out(y, {n, 3456}, a.out.dtype(), ctx.device);
  hygon::GemmSubmission(lhs, a.other, out, false).run(handle, lhs, a.other, out, 0, 0, 1.f, 0.f);
  const int count = n * 3456;
  add_tail<<<(count + 255) / 256, 256, 0, stream>>>(y, store.bias, count);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("launching QKV bias: ") + cudaGetErrorString(error));
}

Support check_device(const Context &ctx) {
  int current = -1, owner = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current < 0 || current != ctx.device.index() ||
      (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != current)))
    return Support::No("QKV Addmm requires its owning device and stream");
  cudaDeviceProp props{};
  if (cudaGetDeviceProperties(&props, current) != cudaSuccess || props.warpSize != 64 ||
      props.sharedMemPerBlock < 32768 || props.maxThreadsPerBlock < 256)
    return Support::No("QKV Addmm requires wave64, 32 KiB LDS and 256 threads");
  const auto *arch = std::strstr(props.name, "gfx936");
  if (!arch || (arch[6] != ':' && arch[6] != '\0'))
    return Support::No("QKV Addmm requires gfx936");
  return Support::Yes();
}

struct Projection final : sdk::Implementation<Contract> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (ctx.device.type() != device || !hygon::matches_addmm_qkv(a, v))
      return Support::No("expected aligned BF16 QKV Addmm with compact transposed weight");
    return check_device(ctx);
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const int total = static_cast<int>(a.out.size(0));
    const int rows = total == 396 ? 384 : total;
    // Schedule neighboring row tiles together to reuse the weight block.
    const dim3 grid((rows + 63) / 64, 3456 / 64);
    const BiasStore store{static_cast<__nv_bfloat16 *>(const_cast<void *>(a.out.data())),
                          static_cast<const __nv_bfloat16 *>(a.bias.data())};
    // The one-stage specialization clamps tail loads and masks tail stores.
    hygon::qkv_projection<1, true><<<grid, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const hygon::QkvPack *>(a.input.data()),
        static_cast<const hygon::QkvPack *>(a.other.data()), store, rows);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("launching QKV Addmm: ") + cudaGetErrorString(error));
    if (rows != total) tail(ctx, a, store, rows);
  }
};

// One 64-column tile belongs to a single plane (1152 % 64 == 0).
// Keep both BF16 roundings of Addmm, then fold the two rotary casts
// into the final store. There is no lane-dependent head arithmetic.
struct PlaneStore {
  float *q, *k;
  __nv_bfloat16 *v;
  const __nv_bfloat16 *bias;
  __device__ void operator()(int row, int col, float dot) const {
    const auto product = __float2bfloat16_rn(dot);
    const auto value = __float2bfloat16_rn(__bfloat162float(product) + __bfloat162float(bias[col]));
    const int offset = row * 1152 + col;
    if (col < 1152)
      q[offset] = __bfloat162float(value);
    else if (col < 2304)
      k[offset - 1152] = __bfloat162float(value);
    else
      v[offset - 2304] = value;
  }
};

struct Packed final : sdk::Implementation<contracts::AddmmQkv> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto rows = a.input.size(0);
    if (ctx.device.type() != device || (rows != 256 && rows != 576 && rows != 748) ||
        a.input.size(1) != 1152 || a.other.size(1) != 3456 ||
        a.input.stride(0) != 1152 || a.input.stride(1) != 1 ||
        a.other.stride(0) != 1 || a.other.stride(1) != 1152 || a.bias.stride(0) != 1)
      return Support::No("expected compact QKV projection with transposed weight");
    for (const auto *out : {&a.q, &a.k, &a.v})
      if (out->stride(0) != 1152 || out->stride(1) != out->size(2) || out->stride(2) != 1)
        return Support::No("expected compact THD planes");
    const auto addr = [](const Tensor &t) { return reinterpret_cast<std::uintptr_t>(t.data()); };
    if ((addr(a.input) | addr(a.other)) % alignof(hygon::QkvPack))
      return Support::No("expected aligned QKV loads");
    const auto overlaps = [&](const Tensor &x, const Tensor &y) {
      return addr(x) < addr(y) + y.numel() * 2 && addr(y) < addr(x) + x.numel() * 2;
    };
    if (overlaps(a.input, a.other) || overlaps(a.input, a.bias) || overlaps(a.other, a.bias))
      return Support::No("expected independent QKV operands");
    return check_device(ctx);
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const int rows = static_cast<int>(a.input.size(0));
    const dim3 grid((rows + 63) / 64, 3456 / 64);
    const PlaneStore store{static_cast<float *>(const_cast<void *>(a.q.data())),
                           static_cast<float *>(const_cast<void *>(a.k.data())),
                           static_cast<__nv_bfloat16 *>(const_cast<void *>(a.v.data())),
                           static_cast<const __nv_bfloat16 *>(a.bias.data())};
    hygon::qkv_projection<1, true><<<grid, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const hygon::QkvPack *>(a.input.data()),
        static_cast<const hygon::QkvPack *>(a.other.data()), store, rows);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("launching split QKV: ") + cudaGetErrorString(error));
  }
};

struct hygon_dtk_addmm_qkv {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_addmm_qkv::publish(sdk::Registry &registry) {
  registry.add<contracts::AddmmQkv>({
      "hygon.dtk.addmm_qkv.planes", contracts::AddmmQkv::hash, Packed::supports,
      [](const Context &, const contracts::AddmmQkv::Args &, const contracts::AddmmQkv::Attrs &) {
        return std::make_unique<Packed>();
      }, device});
  registry.set_default<contracts::AddmmQkv>(device, "hygon.dtk.addmm_qkv.planes");
  registry.add_domain<Contract>({
      "hygon.dtk.addmm.qkv.bf16", Contract::hash, Projection::supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Projection>();
      }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_addmm_qkv)
