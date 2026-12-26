#include "policy.h"
#include "../../../common/workspace.h"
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
    const int plane = blockIdx.y / (1152 / 64);
    const int offset = row * 1152 + col - plane * 1152;
    if (plane == 2)
      v[offset] = value;
    else
      (plane ? k : q)[offset] = __bfloat162float(value);
  }
};

// For smaller vision projections use the existing DTK submission. Fuse
// bias, split and widening in a single pass over the BF16 product.
__global__ void split_product(const __nv_bfloat16 *dots, PlaneStore out, int width) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const int i = blockIdx.y * width + col;
  const int j = blockIdx.y * (3 * width) + col;
  const auto q = __float2bfloat16_rn(__bfloat162float(dots[j]) + __bfloat162float(out.bias[col]));
  const auto k = __float2bfloat16_rn(__bfloat162float(dots[j + width]) + __bfloat162float(out.bias[col + width]));
  out.q[i] = __bfloat162float(q);
  out.k[i] = __bfloat162float(k);
  out.v[i] = __float2bfloat16_rn(__bfloat162float(dots[j + 2 * width]) +
                                __bfloat162float(out.bias[col + 2 * width]));
}

struct Packed final : sdk::Implementation<contracts::AddmmQkv> {
  // Keep the DTK reduction for short last tiles. Replacing them by a
  // padded full tile changes BF16 words for non-integral inputs.
  static std::size_t library_rows(const Args &a) {
    const auto rows = a.input.size(0);
    if (a.input.size(1) != 1152) return rows;
    return (rows == 280 || rows == 288 || rows == 468 || rows == 616) ? rows % 64 : 0;
  }

  explicit Packed(const Args &a)
      : scratch(library_rows(a) * a.other.size(1) * sizeof(__nv_bfloat16)) {}
  const std::size_t scratch;
  std::size_t workspace_size_in_bytes() const override { return scratch; }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto rows = a.input.size(0), depth = a.input.size(1), width = a.other.size(1) / 3;
    const bool direct = depth == 1152 && width == 1152 &&
                        (rows == 256 || rows == 280 || rows == 288 || rows == 468 ||
                         rows == 576 || rows == 616 || rows == 748);
    // The BLAS path also handles compact projections fitting one DTK row tile.
    const bool library = (depth == 512 && width == 512 && rows == 256) ||
                         (rows <= 64 && depth <= 512 && width <= 512);
    if (ctx.device.type() != device || (!direct && !library) ||
        a.input.stride(0) != depth || a.input.stride(1) != 1 ||
        a.bias.stride(0) != 1 ||
        !((depth > 1 && a.other.stride(0) == 1 && a.other.stride(1) == depth) ||
          (depth == 1 && a.other.stride(0) == 3 * width && a.other.stride(1) == 1)))
      return Support::No("expected compact QKV projection with transposed weight");
    for (const auto *out : {&a.q, &a.k, &a.v})
      if (out->stride(0) != width || out->stride(1) != out->size(2) || out->stride(2) != 1)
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
    const auto remaining = library_rows(a);
    const int rows = static_cast<int>(a.input.size(0) - remaining);
    const dim3 grid((rows + 63) / 64, 3456 / 64);
    const PlaneStore store{static_cast<float *>(const_cast<void *>(a.q.data())),
                           static_cast<float *>(const_cast<void *>(a.k.data())),
                           static_cast<__nv_bfloat16 *>(const_cast<void *>(a.v.data())),
                           static_cast<const __nv_bfloat16 *>(a.bias.data())};
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (scratch) {
      provider_detail::check_workspace(ctx, scratch, 16, {&a.input, &a.other, &a.bias, &a.q, &a.k, &a.v});
      static thread_local hygon::GemmHandlePool<Blas> handles;
      const auto handle = handles.get(ctx.device.index());
      hygon::GemmSubmission::bind_stream(handle, stream);
      const auto width = a.other.size(1) / 3;
      const auto depth = a.input.size(1);
      auto *input = static_cast<__nv_bfloat16 *>(const_cast<void *>(a.input.data()));
      const Tensor lhs(input + rows * depth, {remaining, depth}, a.input.dtype(), ctx.device);
      const Tensor dots(ctx.workspace, {remaining, 3 * width}, a.input.dtype(), ctx.device);
      hygon::GemmSubmission(lhs, a.other, dots, false).run(handle, lhs, a.other, dots, 0, 0, 1.f, 0.f);
      const auto offset = rows * width;
      const PlaneStore last{store.q + offset, store.k + offset, store.v + offset, store.bias};
      split_product<<<dim3((width + 255) / 256, remaining), 256, 0, stream>>>(
          static_cast<const __nv_bfloat16 *>(ctx.workspace), last, width);
      const auto error = cudaGetLastError();
      if (error != cudaSuccess)
        throw std::runtime_error(std::string("packing DTK QKV: ") + cudaGetErrorString(error));
      // Do not retain a borrowed nonblocking stream past its lifetime.
      if (stream) hygon::GemmSubmission::bind_stream(handle, nullptr);
    }
    if (rows) {
      hygon::qkv_projection<1, true><<<grid, 256, 0, stream>>>(
          static_cast<const hygon::QkvPack *>(a.input.data()),
          static_cast<const hygon::QkvPack *>(a.other.data()), store, rows);
    }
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
      [](const Context &, const contracts::AddmmQkv::Args &a, const contracts::AddmmQkv::Attrs &) {
        return std::make_unique<Packed>(a);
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
