#include <infini/ops/contracts/convolution_backward.h>
#include "../../../common/workspace.h"
#include "../gemm/handle_policy.h"
#include "../gemm/submission.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <stdexcept>

// Avoid including both HIP and DTK compatibility headers in device code.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::ConvolutionBackward;
constexpr auto device = Device::Type::kHygon;
constexpr int edge = 14, taps = 3 * edge * edge, threads = 256;

struct Blas {
  using BlasHandle = cublasHandle_t;
  static constexpr auto kSuccess = cudaSuccess;
  static constexpr auto GetDevice = cudaGetDevice;
  static constexpr auto SetDevice = cudaSetDevice;
  static constexpr auto BlasCreate = cublasCreate;
  static constexpr auto BlasDestroy = cublasDestroy;
};

// One pass over X, two adjacent pixels per lane. The last blocks in the
// same grid compute db, preserving the native 256-way FP32 tree.
__global__ void pack_and_sum(const float *x, const float *dy, float *packed, float *db,
                             int width, int positions, int blocks) {
  const int lane = threadIdx.x;
  if (blockIdx.x < blocks) {
    const int pair = blockIdx.x * threads + lane;
    if (pair >= positions * (taps / 2)) return;
    const int p = pair / (taps / 2), k = pair % (taps / 2);
    const int row = (k / 98 * width + p / width) * edge + k / 7 % edge;
    const int col = p % width * edge + k % 7 * 2;
    const float *src = x + row * width * edge + col;
    __builtin_memcpy(packed + pair * 2, __builtin_assume_aligned(src, 8), 8);
    return;
  }

  const int c = blockIdx.x - blocks;
  float sum = 0.f;
  for (int i = lane; i < positions; i += threads)
    sum += dy[c * positions + i];
  __shared__ float partial[threads];
  partial[lane] = sum;
#pragma unroll
  for (int stride = threads / 2; stride; stride /= 2) {
    __syncthreads();
    if (lane < stride) partial[lane] += partial[lane + stride];
  }
  if (!lane) db[c] = partial[0];
}

struct PatchPlan final : sdk::Implementation<Contract> {
  explicit PatchPlan(const Args &a) : bytes(a.input.numel() * sizeof(float)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes; }

  static Support accepts(const Context &ctx, const Args &a, const Attrs &v) {
    // Called after the common rule checks all ranks, dtypes and output shapes.
    if (ctx.device.type() != device || !ctx.stream || v.deterministic || v.groups != 1 ||
        a.grad_input || !a.grad_weight || !a.grad_bias ||
        a.input.size(0) != 1 || a.input.size(1) != 3 ||
        !a.input.IsContiguous() || !a.weight.IsContiguous() || !a.grad_out.IsContiguous() ||
        !a.grad_weight->IsContiguous() || !a.grad_bias->IsContiguous())
      return Support::No("expected compact RGB dW+db without a deterministic request");
    for (int i = 0; i < 2; ++i)
      if (a.weight.size(i + 2) != edge || v.stride[i] != edge || v.padding[i] ||
          v.dilation[i] != 1 || a.input.size(i + 2) % edge)
        return Support::No("expected nonoverlapping full 14x14 patches");

    const auto side = a.input.size(2), channels = a.weight.size(0);
    if (a.input.size(3) != side ||
        !(((side == 336 || side == 448) && channels == 1024) ||
          (side == 896 && channels == 1152)))
      return Support::No("unsupported RGB patch grid or channel count");
    for (const auto *t : {&a.input, &a.grad_out, &*a.grad_weight})
      if (reinterpret_cast<std::uintptr_t>(t->data()) % 16)
        return Support::No("patch BLAS requires 16-byte matrix alignment");
    int current = -1, owner = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
        hipStreamGetDevice(ctx.stream, &owner) || owner != current)
      return Support::No("patch BLAS requires its owning device and stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    provider_detail::check_workspace(ctx, bytes, 16,
        {&a.input, &a.weight, &a.grad_out, &*a.grad_weight, &*a.grad_bias});
    static thread_local hygon::GemmHandlePool<Blas> handles;
    const auto handle = handles.get(ctx.device.index());
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    hygon::GemmSubmission::bind_stream(handle, stream);
    const int width = a.grad_out.size(3), positions = width * width;
    const int channels = a.grad_out.size(1);
    const int blocks = (positions * (taps / 2) + threads - 1) / threads;
    const auto *dy = static_cast<const float *>(a.grad_out.data());
    auto *packed = static_cast<float *>(ctx.workspace);
    auto *db = static_cast<float *>(const_cast<void *>(a.grad_bias->data()));
    auto *dw = static_cast<float *>(const_cast<void *>(a.grad_weight->data()));
    pack_and_sum<<<blocks + channels, threads, 0, stream>>>(
        static_cast<const float *>(a.input.data()), dy, packed, db, width, positions, blocks);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));

    // Column-major [588,P] x [P,C] writes OIHW directly. No filter
    // transpose or intermediate gradient. BLAS may reassociate the sum.
    const float alpha = 1.f, beta = 0.f;
    hygon::check_gemm_status(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        taps, channels, positions, &alpha, packed, taps, dy, positions, &beta, dw, taps),
        "submitting FP32 patch dW");
  }

  const std::size_t bytes;
};

struct hygon_dtk_patch_backward_blas {
  static void publish(sdk::Registry &);
};

void hygon_dtk_patch_backward_blas::publish(sdk::Registry &registry) {
  registry.add_binding_limited<Contract>({
      "hygon.dtk.patch_backward_blas", Contract::hash, PatchPlan::accepts,
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<PatchPlan>(a);
      }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_patch_backward_blas)
