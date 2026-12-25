#include "../common/active_stream.h"
#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using Forward = contracts::VocabCrossEntropy;
using Backward = contracts::VocabCrossEntropyBackward;
constexpr auto device = Device::Type::kNvidia;
constexpr unsigned threads = 256;

struct RowMax {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// One block owns a full row. The two FP32 statistics are the only saved
// intermediates, independent of vocabulary size.
template <class T>
__global__ void forward(const T *logits, const std::int64_t *labels, float *loss,
                        float *maxima, float *inverse, std::uint64_t rows, std::uint64_t width) {
  using Reduce = cub::BlockReduce<float, threads>;
  __shared__ typename Reduce::TempStorage scratch;
  __shared__ float maximum;
  for (std::uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto label = labels[row];
    if (label < 0 || std::uint64_t(label) >= width) {
      if (!threadIdx.x) loss[row] = maxima[row] = inverse[row] = CUDART_NAN_F;
      continue;
    }
    const T *x = logits + row * width;
    float local_max = -CUDART_INF_F;
    for (std::uint64_t j = threadIdx.x; j < width; j += threads)
      local_max = fmaxf(local_max, float(x[j]));
    const float m = Reduce(scratch).Reduce(local_max, RowMax{});
    if (!threadIdx.x) maximum = m;
    __syncthreads();
    float local_sum = 0;
    for (std::uint64_t j = threadIdx.x; j < width; j += threads)
      local_sum += expf(float(x[j]) - maximum);
    const float sum = Reduce(scratch).Sum(local_sum);
    if (!threadIdx.x) {
      maxima[row] = m;
      inverse[row] = 1.0f / sum;
      loss[row] = (m - float(x[label])) + logf(sum);
    }
    __syncthreads();
  }
}

template <class T>
__global__ void backward(const T *logits, const std::int64_t *labels, const float *maxima,
                         const float *inverse, const float *grad, std::uint64_t grad_stride,
                         T *out, std::uint64_t rows, std::uint64_t width) {
  for (std::uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto label = labels[row];
    T *dx = out + row * width;
    if (label < 0 || std::uint64_t(label) >= width) {
      for (std::uint64_t j = threadIdx.x; j < width; j += threads) dx[j] = T(CUDART_NAN_F);
      continue;
    }
    const T *x = logits + row * width;
    const float m = maxima[row], scale = inverse[row], dy = grad[row * grad_stride];
    for (std::uint64_t j = threadIdx.x; j < width; j += threads) {
      const float p = expf(float(x[j]) - m) * scale;
      dx[j] = T((p - float(std::uint64_t(label) == j)) * dy);
    }
  }
}

template <class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  if (!nvidia::owns_stream(ctx)) return Support::No("Vocabulary loss requires the selected CUDA stream");
  if (!a.logits.IsContiguous() || !a.targets.IsContiguous() ||
      !a.row_max.IsContiguous() || !a.inverse_sum.IsContiguous())
    return Support::No("Vocabulary loss requires contiguous logits, targets and saved statistics");
  if constexpr (std::is_same_v<Op, Forward>) {
    if (!a.loss.IsContiguous()) return Support::No("Loss output must be contiguous");
  } else {
    if (!a.grad_logits.IsContiguous() || a.grad_loss.stride(0) < 0)
      return Support::No("Expected contiguous logits gradient and nonnegative loss gradient stride");
  }
  return Support::Yes();
}

template <class T>
T *destination(const Tensor &t) {
  return static_cast<T *>(const_cast<void *>(t.data()));
}

template <class Op>
class Plan final : public sdk::Implementation<Op> {
  template <class T>
  static void launch(const typename Op::Args &a, cudaStream_t stream) {
    const auto rows = a.logits.size(0), width = a.logits.size(1);
    if (!rows) return;
    const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, rows));
    const auto *x = static_cast<const T *>(a.logits.data());
    const auto *ids = static_cast<const std::int64_t *>(a.targets.data());
    if constexpr (std::is_same_v<Op, Forward>) {
      forward<<<blocks, threads, 0, stream>>>(x, ids, destination<float>(a.loss),
          destination<float>(a.row_max), destination<float>(a.inverse_sum), rows, width);
    } else {
      backward<<<blocks, threads, 0, stream>>>(x, ids, static_cast<const float *>(a.row_max.data()),
          static_cast<const float *>(a.inverse_sum.data()), static_cast<const float *>(a.grad_loss.data()),
          a.grad_loss.stride(0), destination<T>(a.grad_logits), rows, width);
    }
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) override {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    switch (a.logits.dtype()) {
      case DataType::kFloat32: return launch<float>(a, stream);
      case DataType::kFloat16: return launch<__half>(a, stream);
      case DataType::kBFloat16: return launch<__nv_bfloat16>(a, stream);
      default: throw std::invalid_argument("Unsupported vocabulary logits type");
    }
  }
};

template <class Op>
void add(sdk::Registry &r, const std::string &id) {
  r.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>();
      }, device});
  r.set_default<Op>(device, id);
}
struct nvidia_cuda_vocab_cross_entropy final {
  static void publish(sdk::Registry &r);
};

void nvidia_cuda_vocab_cross_entropy::publish(sdk::Registry &r) {
  add<Forward>(r, "nvidia.cuda.vocab_cross_entropy");
  add<Backward>(r, "nvidia.cuda.vocab_cross_entropy_backward");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_vocab_cross_entropy)
