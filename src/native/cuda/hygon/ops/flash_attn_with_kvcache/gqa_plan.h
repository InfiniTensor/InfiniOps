#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <memory>
#include <limits>
#include "gqa_embedded_kernels.h"
namespace infini::ops::hygon_cache_decode {
class GqaPlan {
  CUmodule modules_[2]{};
  CUfunction functions_[2]{};
  int device_ = -1, batch_ = 0, heads_ = 0, index_ = 0;
  GqaPlan() = default;
 public:
  GqaPlan(const GqaPlan&) = delete;
  GqaPlan& operator=(const GqaPlan&) = delete;
  static bool Eligible(Tensor q, Tensor k, Tensor v, Tensor lengths,
                       Tensor table, Tensor y) {
    if (q.size(1) != 1 || q.size(3) != 128 || k.size(1) != 256 ||
        q.size(2) / k.size(2) != 7 || table.size(1) != 1 ||
        k.size(2) > 65535 || q.size(0) > 65535 || k.size(0) > INT_MAX)
      return false;
    for (const auto& t : {q,k,v,lengths,table,y})
      if (!t.IsContiguous() || (reinterpret_cast<uintptr_t>(t.data()) & 15u))
        return false;
    return q.size(0) <= std::numeric_limits<size_t>::max() /
                            (size_t(k.size(2)) * 4 * 16 * 130 * sizeof(float));
  }
  static std::shared_ptr<GqaPlan> Create(Tensor q, Tensor k, Tensor v,
                                       Tensor lengths, Tensor table, Tensor y) {
    if (!Eligible(q,k,v,lengths,table,y)) return {};
    auto p = std::shared_ptr<GqaPlan>(new GqaPlan);
    p->batch_=int(q.size(0)); p->heads_=int(k.size(2));
    p->index_=q.dtype()==DataType::kBFloat16 ? 2 : 0;
    if (cudaGetDevice(&p->device_)!=cudaSuccess) return {};
    const unsigned char* images[]={gqa_kernel_0,gqa_kernel_1,gqa_kernel_2,gqa_kernel_3};
    const char* names[]={"split_gqa","combine_gqa"};
    for (int i=0;i<2;++i) {
      if (cuModuleLoadData(&p->modules_[i],images[p->index_+i])!=CUDA_SUCCESS ||
          cuModuleGetFunction(&p->functions_[i],p->modules_[i],names[i])!=CUDA_SUCCESS)
        return {};
    }
    return p;
  }
  ~GqaPlan() noexcept {
    if (!modules_[0] && !modules_[1]) return;
    int current=-1;
    if (cudaGetDevice(&current)!=cudaSuccess) return;
    if (current!=device_ && cudaSetDevice(device_)!=cudaSuccess) return;
    for (auto module : modules_) if (module) (void)cuModuleUnload(module);
    if (current!=device_) (void)cudaSetDevice(current);
  }
  size_t Bytes() const { return size_t(batch_)*heads_*4*16*130*sizeof(float); }
  bool Matches(Tensor q, Tensor k, Tensor v, Tensor lengths, Tensor table, Tensor y) const {
    return int(q.size(0))==batch_ && int(k.size(2))==heads_ &&
           (q.dtype()==DataType::kBFloat16 ? 2 : 0)==index_ &&
           Eligible(q,k,v,lengths,table,y);
  }
  void Run(Tensor q, Tensor k, Tensor v, Tensor lengths, Tensor table, Tensor y,
           float scale, void* workspace, void* stream) const {
    void *qp=q.data(),*kp=k.data(),*vp=v.data(),*lp=lengths.data(),*tp=table.data();
    void *sp=workspace,*zp=static_cast<float*>(workspace)+size_t(batch_)*heads_*4*16*128;
    void *yp=y.data(),*global_scratch=nullptr,*profile=nullptr;
    int heads=heads_,pages=int(k.size(0));
    void* args[]={&qp,&kp,&vp,&lp,&tp,&sp,&zp,&heads,&pages,&scale,&global_scratch,&profile};
    if (cuLaunchKernel(functions_[0],batch_,heads_,4,256,1,1,16384,
                       reinterpret_cast<CUstream>(stream),args,nullptr)!=CUDA_SUCCESS)
      throw std::runtime_error("GQA split launch failed");
    void* combine[]={&sp,&zp,&yp,&heads,&global_scratch,&profile};
    if (cuLaunchKernel(functions_[1],batch_,heads_,7,256,1,1,2048,
                       reinterpret_cast<CUstream>(stream),combine,nullptr)!=CUDA_SUCCESS)
      throw std::runtime_error("GQA combine launch failed");
  }
};
}
