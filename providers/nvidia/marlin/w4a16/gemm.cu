#include <cuda_bf16.h>

#include "submission.h"
#include "storage.h"
#include "launch.h"
#include "core/scalar_type.hpp"
#include "marlin.cuh"

namespace infini::ops::nvidia_marlin {
inline std::size_t align256(std::size_t bytes) {
  if (bytes > std::numeric_limits<std::size_t>::max()-255)
    throw std::overflow_error("W4 workspace alignment overflow");
  return (bytes+255)&~std::size_t(255);
}
inline std::size_t append(std::size_t& total, std::size_t size) {
  const auto result = align256(total);
  if (size > std::numeric_limits<std::size_t>::max()-result)
    throw std::overflow_error("W4 workspace sum overflow");
  total = result + size;
  return result;
}
template <typename T>
__global__ void epilogue(T* output, const T* bias, std::size_t count, int n, float alpha) {
  const std::size_t i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (i < count) {
    const float value = float(output[i])*alpha + (bias ? float(bias[i%n]) : 0.f);
    output[i] = T(value);
  }
}

Gemm::Gemm(const GemmBindings &b, GemmAttrs attrs)
    : attrs_(attrs), m_(b.a.size(0)), k_(b.a.size(1)), n_(b.out.size(1)), device_(b.a.device().index()) {
  storage::require(b.a.device().type() == Device::Type::kNvidia, "W4 requires one NVIDIA device");
  if (!attrs_.full && storage::present(b.perm) && b.g_idx && b.g_idx->data())
    storage::address(b.g_idx, 16);
  int shared;
  info(device_, sms_, shared);
  // Original FP32 reduction requirement, A permutation temporary and stream locks.
  const auto max_m = std::min<std::int64_t>(((m_+15)/16)*16,64);
  ctmp_ = append(bytes_, storage::mul(storage::mul(sms_,max_m),marlin::max_thread_n*sizeof(float)));
  atmp_ = append(bytes_, storage::present(b.perm) ? storage::mul(storage::mul(m_,k_),b.a.element_size()) : 0);
  locks_ = append(bytes_, storage::mul(sms_,sizeof(int)));
  bytes_ = align256(bytes_);
}

void Gemm::run(cudaStream_t stream, void *workspace, std::size_t available, const GemmBindings &b) const {
  for (const auto *t : {&b.a,&b.weight,&b.scales,b.zeros,&b.out}) storage::address(t,16);
  for (const auto *t : {b.g_idx,b.perm,b.bias}) storage::address(t,4);
  if (!attrs_.full && storage::present(b.perm)) storage::address(b.g_idx,16);
  for (const auto *t : {&b.a,&b.weight,&b.scales,b.zeros,b.g_idx,b.perm,b.bias}) storage::disjoint(b.out,t);
  storage::require(workspace && available >= bytes_ &&
                  reinterpret_cast<std::uintptr_t>(workspace)%256 == 0, "W4 GEMM requires aligned external workspace");
  for (const auto *t : {&b.a,&b.weight,&b.scales,b.zeros,b.g_idx,b.perm,b.bias,&b.out})
    if (t) storage::disjoint(workspace,bytes_,t->data(),storage::span(*t));
  DeviceGuard guard(device_);
  no_capture(stream);
  auto *memory = static_cast<std::byte *>(workspace);
  check(cudaMemsetAsync(memory+locks_,0,sms_*sizeof(int),stream), "W4 lock reset");
  const auto type = b.a.dtype() == DataType::kFloat16 ? vllm::kFloat16 : vllm::kBFloat16;
  const auto btype = attrs_.scheme == 0 ? vllm::kU4 : vllm::kU4B8;
  const bool act = storage::present(b.perm);
  const int group = act && !attrs_.full ? 0 : (b.scales.size(0) == 1 ? -1 : int(attrs_.group_size));
  auto *output = const_cast<void *>(b.out.data());
  marlin::marlin_mm(b.a.data(),b.weight.data(),output,memory+ctmp_,nullptr,
      nullptr,const_cast<void *>(b.scales.data()),nullptr,
      storage::present(b.zeros) ? const_cast<void *>(b.zeros->data()) : nullptr,
      act ? const_cast<void *>(b.g_idx->data()) : nullptr,
      act ? const_cast<void *>(b.perm->data()) : nullptr,
      act ? memory+atmp_ : nullptr,m_,n_,k_,b.a.stride(0),memory+locks_,
      type,btype,type,type,false,act,attrs_.full,attrs_.scheme == 0,b.scales.size(0),group,
      device_,stream,-1,-1,sms_,false,true,false);
  check(cudaGetLastError(), "W4 Marlin GEMM launch");
  if (attrs_.alpha != 1.f || storage::present(b.bias)) {
    const auto count = b.out.numel();
    const auto *bias = storage::present(b.bias) ? b.bias->data() : nullptr;
    if (b.a.dtype() == DataType::kFloat16)
      epilogue<<<(count+255)/256,256,0,stream>>>(static_cast<half *>(output),static_cast<const half *>(bias),count,n_,attrs_.alpha);
    else
      epilogue<<<(count+255)/256,256,0,stream>>>(static_cast<nv_bfloat16 *>(output),static_cast<const nv_bfloat16 *>(bias),count,n_,attrs_.alpha);
    check(cudaGetLastError(), "W4 alpha/bias epilogue");
  }
}
} // namespace infini::ops::nvidia_marlin
