#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>
#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mcr/mc_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
template <class T> const T *read(const Tensor &t) { return static_cast<const T *>(t.data()); }
template <class T> T *write(const Tensor &t) { return static_cast<T *>(const_cast<void *>(t.data())); }

template <class T> __global__ void forward(const T *x, const int64_t *targets, float *loss,
                                            float *maxima, float *inverse, int rows, int width) {
  __shared__ float shared[256];
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    float m = -INFINITY;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
      float value = static_cast<float>(x[std::size_t(row) * width + col]);
      m = isnan(value) ? value : (isnan(m) ? m : fmaxf(m, value));
    }
    shared[threadIdx.x] = m; __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
      if (threadIdx.x < stride) { float a = shared[threadIdx.x], b = shared[threadIdx.x + stride]; shared[threadIdx.x] = isnan(a) ? a : (isnan(b) ? b : fmaxf(a,b)); }
      __syncthreads();
    }
    m = shared[0]; float sum = 0;
    for (int col = threadIdx.x; col < width; col += blockDim.x) sum += expf(static_cast<float>(x[std::size_t(row)*width+col])-m);
    __syncthreads(); shared[threadIdx.x] = sum; __syncthreads();
    for (int stride = 128; stride; stride /= 2) { if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x+stride]; __syncthreads(); }
    if (!threadIdx.x) {
      const int64_t target = targets[row];
      maxima[row] = m; inverse[row] = 1.f/shared[0];
      loss[row] = target < 0 || target >= width ? NAN : (m - static_cast<float>(x[std::size_t(row)*width+target])) + logf(shared[0]);
    }
    __syncthreads();
  }
}
template <class T> __global__ void backward(const T *x,const int64_t *targets,const float *maxima,
  const float *inverse,const float *grad,T *out,int rows,int width) {
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t target=targets[row];
    for (int col=threadIdx.x;col<width;col+=blockDim.x) {
      const std::size_t i=std::size_t(row)*width+col;
      float result = target < 0 || target >= width ? NAN : (expf(static_cast<float>(x[i])-maxima[row])*inverse[row]-(col==target ? 1.f : 0.f))*grad[row];
      out[i]=static_cast<T>(result);
    }
  }
}
void check() { auto s=mcPeekAtLastError(); if(s!=mcSuccess) throw std::runtime_error(mcGetErrorString(s)); }
template<class A> Support support(const Context &c,const A &a) {
  int current=-1;
  if (mcGetDevice(&current)!=mcSuccess || current!=c.device.index() || !a.logits.IsContiguous() || !a.targets.IsContiguous() ||
      a.logits.size(0)>std::numeric_limits<int>::max() || a.logits.size(1)>std::numeric_limits<int>::max())
    return Support::No("MetaX vocab cross entropy requires contiguous tensors on current device and int32 dimensions");
  return Support::Yes();
}
template<class T> void run_f(const Context &c,const contracts::VocabCrossEntropy::Args &a) {
  int rows=a.logits.size(0), width=a.logits.size(1); if(!rows)return;
  forward<T><<<std::min(rows,65535),256,0,static_cast<mcStream_t>(c.stream)>>>(read<T>(a.logits),read<int64_t>(a.targets),write<float>(a.loss),write<float>(a.row_max),write<float>(a.inverse_sum),rows,width);check();
}
template<class T> void run_b(const Context &c,const contracts::VocabCrossEntropyBackward::Args &a) {
  int rows=a.logits.size(0), width=a.logits.size(1); if(!rows)return;
  backward<T><<<std::min(rows,65535),256,0,static_cast<mcStream_t>(c.stream)>>>(read<T>(a.logits),read<int64_t>(a.targets),read<float>(a.row_max),read<float>(a.inverse_sum),read<float>(a.grad_loss),write<T>(a.grad_logits),rows,width);check();
}
class Forward final:public sdk::Kernel<contracts::VocabCrossEntropy> {
 void execute(const Context &c,const contracts::VocabCrossEntropy::Args &a,const contracts::VocabCrossEntropy::Attrs &) override {
  switch(a.logits.dtype()){case DataType::kFloat32:run_f<float>(c,a);break;case DataType::kFloat16:run_f<__half>(c,a);break;case DataType::kBFloat16:run_f<__maca_bfloat16>(c,a);break;default:throw std::invalid_argument("unsupported dtype");}
 }
};
class Backward final:public sdk::Kernel<contracts::VocabCrossEntropyBackward> {
 void execute(const Context &c,const contracts::VocabCrossEntropyBackward::Args &a,const contracts::VocabCrossEntropyBackward::Attrs &) override {
  switch(a.logits.dtype()){case DataType::kFloat32:run_b<float>(c,a);break;case DataType::kFloat16:run_b<__half>(c,a);break;case DataType::kBFloat16:run_b<__maca_bfloat16>(c,a);break;default:throw std::invalid_argument("unsupported dtype");}
 }
};
void reg(sdk::Registry &r) {
 using F=contracts::VocabCrossEntropy;using B=contracts::VocabCrossEntropyBackward;
 const std::string f=std::string("metax.maca.vocab_cross_entropy:")+F::hash,b=std::string("metax.maca.vocab_cross_entropy_backward:")+B::hash;
 r.add<F>({f,F::hash,[](const Context &c,const F::Args &a,const F::Attrs &){if(!a.loss.IsContiguous()||!a.row_max.IsContiguous()||!a.inverse_sum.IsContiguous())return Support::No("contiguous outputs required");return support(c,a);},[](const Context &,const F::Args &,const F::Attrs &){return std::make_unique<Forward>();},device});
 r.add<B>({b,B::hash,[](const Context &c,const B::Args &a,const B::Attrs &){if(!a.row_max.IsContiguous()||!a.inverse_sum.IsContiguous()||!a.grad_loss.IsContiguous()||!a.grad_logits.IsContiguous())return Support::No("contiguous inputs and output required");return support(c,a);},[](const Context &,const B::Args &,const B::Attrs &){return std::make_unique<Backward>();},device});
#ifndef INFINIOPS_BUILDING_LIBRARY
  // Standalone source attachments have no product recipe.
 r.set_default<F>(device,f);r.set_default<B>(device,b);
#endif
}
}
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_vocab_cross_entropy,reg)
