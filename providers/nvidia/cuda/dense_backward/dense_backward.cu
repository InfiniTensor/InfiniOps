#include "../common/active_stream.h"
#include <infini/ops/contracts/embedding_dense_backward.h>
#include <infini/ops/contracts/softmax_backward.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using Softmax = contracts::SoftmaxBackward;
using Embedding = contracts::EmbeddingDenseBackward;
constexpr auto device = Device::Type::kNvidia;
constexpr unsigned threads = 256;

using infini::ops::nvidia::owns_stream;

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

unsigned blocks(std::uint64_t rows) {
  return static_cast<unsigned>(std::min<std::uint64_t>(65535, rows));
}

template <class T>
__global__ void softmax_grad(const T *grad, const T *prob, T *out,
                             std::uint64_t rows, std::uint64_t width) {
  using Reduce = cub::BlockReduce<float, threads>;
  __shared__ typename Reduce::TempStorage buffer;
  __shared__ float dot;
  for (std::uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto start = row * width;
    float partial = 0;
    for (std::uint64_t i = threadIdx.x; i < width; i += threads)
      partial += float(grad[start + i]) * float(prob[start + i]);
    const float sum = Reduce(buffer).Sum(partial);
    if (!threadIdx.x) dot = sum;
    __syncthreads();
    for (std::uint64_t i = threadIdx.x; i < width; i += threads)
      out[start + i] = T(float(prob[start + i]) * (float(grad[start + i]) - dot));
    __syncthreads();
  }
}

// One owner per distinct row. Keep duplicate accumulation in input order and
// avoid a second FP32 copy of the complete vocabulary table.
template <class T, class Index>
__global__ void embedding_grad(const T *grad, const Index *ids, T *out,
                               std::uint64_t rows, std::uint64_t width,
                               std::uint64_t vocab, std::int64_t padding) {
  // Cache a bounded prefix of matching rows per block. Any remaining
  // matches are accumulated in order without changing the supported domain.
  constexpr unsigned capacity = 256;
  __shared__ std::uint64_t matches[capacity], tail;
  __shared__ unsigned matched;
  for (std::uint64_t first = blockIdx.x; first < rows; first += gridDim.x) {
    const auto id = ids[first];
    if (id < 0 || std::uint64_t(id) >= vocab || id == padding) continue;
    bool seen = false;
    for (std::uint64_t i = threadIdx.x; i < first; i += threads)
      seen |= ids[i] == id;
    if (__syncthreads_or(seen)) continue;
    if (threadIdx.x == 0) {
      unsigned used = 0;
      std::uint64_t i = first + 1;
      for (; i < rows && used < capacity; ++i)
        if (ids[i] == id) matches[used++] = i;
      matched = used;
      tail = i;
    }
    __syncthreads();
    for (std::uint64_t col = threadIdx.x; col < width; col += threads) {
      float sum = float(grad[first * width + col]);
      for (unsigned k = 0; k < matched; ++k)
        sum += float(grad[matches[k] * width + col]);
      for (std::uint64_t i = tail; i < rows; ++i)
        if (ids[i] == id) sum += float(grad[i * width + col]);
      out[std::uint64_t(id) * width + col] = T(sum);
    }
    __syncthreads();
  }
}

template <class T>
void launch(const Softmax::Args &a, const Softmax::Attrs &, cudaStream_t stream) {
  if (!a.output.numel()) return;
  const auto width = a.output.size(a.output.ndim() - 1);
  const auto rows = a.output.numel() / width;
  softmax_grad<T><<<blocks(rows), threads, 0, stream>>>(
      static_cast<const T *>(a.grad_output.data()), static_cast<const T *>(a.output.data()),
      static_cast<T *>(const_cast<void *>(a.grad_input.data())), rows, width);
  check(cudaPeekAtLastError());
}

template <class T>
void launch(const Embedding::Args &a, const Embedding::Attrs &attrs, cudaStream_t stream) {
  auto *table = static_cast<T *>(const_cast<void *>(a.grad_weight.data()));
  check(cudaMemsetAsync(table, 0, a.grad_weight.numel() * sizeof(T), stream));
  const auto rows = a.indices.numel();
  if (!rows) return;
  const auto scatter = [&](auto *indices) {
    embedding_grad<<<blocks(rows), threads, 0, stream>>>(
        static_cast<const T *>(a.grad_output.data()), indices, table, rows, a.grad_weight.size(1),
        a.grad_weight.size(0), attrs.padding_idx);
  };
  if (a.indices.dtype() == DataType::kInt32) scatter(static_cast<const std::int32_t *>(a.indices.data()));
  else scatter(static_cast<const std::int64_t *>(a.indices.data()));
  check(cudaPeekAtLastError());
}

template <class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &attrs) {
  const auto type = a.grad_output.dtype();
  if (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16)
    return Support::No("CUDA gradients require FP32, FP16 or BF16");
  const auto local = [&](const Tensor &t) { return t.device() == ctx.device && t.IsContiguous(); };
  if (!local(a.grad_output) || !owns_stream(ctx))
    return Support::No("CUDA gradient requires contiguous storage and the active stream context");
  if constexpr (std::is_same_v<Op, Softmax>) {
    if (!local(a.output) || !local(a.grad_input) ||
        (attrs.dim != -1 && attrs.dim != std::int64_t(a.output.ndim()) - 1))
      return Support::No("CUDA softmax backward requires contiguous last-axis inputs");
  } else {
    if (!local(a.indices) || !local(a.grad_weight))
      return Support::No("CUDA embedding backward requires contiguous indices and output");
    if (attrs.scale_grad_by_freq)
      return Support::No("CUDA embedding backward has no per-contribution frequency scaling");
  }
  return Support::Yes();
}

template <class Op>
class Plan final : public sdk::Implementation<Op> {
 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &attrs) override {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    switch (a.grad_output.dtype()) {
      case DataType::kFloat32: launch<float>(a, attrs, stream); break;
      case DataType::kFloat16: launch<__half>(a, attrs, stream); break;
      case DataType::kBFloat16: launch<__nv_bfloat16>(a, attrs, stream); break;
      default: throw std::invalid_argument("Unexpected gradient type");
    }
  }
};

template <class Op>
void add(sdk::Registry &registry, const std::string &id) {
  registry.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>();
      }, device});
  registry.set_default<Op>(device, id);
}

struct nvidia_cuda_dense_backward final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_dense_backward::publish(sdk::Registry &registry) {
  add<Softmax>(registry, "nvidia.cuda.softmax_backward");
  add<Embedding>(registry, "nvidia.cuda.embedding_dense_backward");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_dense_backward)
