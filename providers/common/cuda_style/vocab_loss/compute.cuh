#pragma once
#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infini::ops::cuda_style::vocab_loss {
using Forward = contracts::VocabCrossEntropy;
using Backward = contracts::VocabCrossEntropyBackward;
constexpr unsigned threads = 256;

// Use the original two-stage MACA reduction without assuming a native wave size.
template <class T> __global__ void forward(const T *x, const std::int64_t *targets, float *loss,
                                            float *maxima, float *inverse, std::int64_t rows, std::int64_t width) {
  __shared__ float shared[threads];
  for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float m = -INFINITY;
    for (std::int64_t col = threadIdx.x; col < width; col += blockDim.x) {
      float value = static_cast<float>(x[std::size_t(row) * width + col]);
      m = isnan(value) ? value : (isnan(m) ? m : fmaxf(m, value));
    }
    shared[threadIdx.x] = m; __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
      if (threadIdx.x < stride) { float a = shared[threadIdx.x], b = shared[threadIdx.x + stride]; shared[threadIdx.x] = isnan(a) ? a : (isnan(b) ? b : fmaxf(a,b)); }
      __syncthreads();
    }
    m = shared[0]; float sum = 0;
    for (std::int64_t col = threadIdx.x; col < width; col += blockDim.x) sum += expf(static_cast<float>(x[std::size_t(row)*width+col])-m);
    __syncthreads(); shared[threadIdx.x] = sum; __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) { if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x+stride]; __syncthreads(); }
    if (!threadIdx.x) {
      const std::int64_t target = targets[row];
      maxima[row] = m; inverse[row] = 1.f/shared[0];
      loss[row] = target < 0 || target >= width ? NAN : (m - static_cast<float>(x[std::size_t(row)*width+target])) + logf(shared[0]);
    }
    __syncthreads();
  }
}
template <class T> __global__ void backward(const T *x,const std::int64_t *targets,const float *maxima,
  const float *inverse,const float *grad, std::int64_t stride, T *out,std::int64_t rows,std::int64_t width) {
  for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const std::int64_t target=targets[row];
    for (std::int64_t col=threadIdx.x;col<width;col+=blockDim.x) {
      const std::size_t i=std::size_t(row)*width+col;
      float result = target < 0 || target >= width ? NAN : (expf(static_cast<float>(x[i])-maxima[row])*inverse[row]-(col==target ? 1.f : 0.f))*grad[row * stride];
      out[i]=static_cast<T>(result);
    }
  }
}
template <class Backend, class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  if (!ctx.stream || !Backend::current(ctx)) return Support::No("Vocabulary loss requires the selected device stream");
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

template <class Backend, class Op>
class Plan final : public sdk::Implementation<Op> {
  template <class T>
  static void launch(const typename Op::Args &a, typename Backend::Stream stream) {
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
    Backend::check_launch();
  }
 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) override {
    const auto stream = static_cast<typename Backend::Stream>(ctx.stream);
    switch (a.logits.dtype()) {
      case DataType::kFloat32: return launch<float>(a, stream);
      case DataType::kFloat16: return launch<__half>(a, stream);
      case DataType::kBFloat16: return launch<typename Backend::BFloat16>(a, stream);
      default: throw std::invalid_argument("Unsupported vocabulary logits type");
    }
  }
};

template <class Backend, class Op>
void add(sdk::Registry &r, const std::string &id, bool make_default = true) {
  constexpr auto device = Backend::device;
  r.add<Op>({id, Op::hash, supports<Backend, Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Backend, Op>>();
      }, device});
  if (make_default) r.set_default<Op>(device, id);
}

template<class Backend>
void install(sdk::Registry &r, const std::string &prefix) {
  add<Backend, Forward>(r, prefix + ".vocab_cross_entropy");
  add<Backend, Backward>(r, prefix + ".vocab_cross_entropy_backward");
}
} // namespace infini::ops::cuda_style::vocab_loss
