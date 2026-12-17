#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <memory>
#include <cstdlib>
#include "q9_images.h"
namespace infini::ops::hygon_cache_decode {
class Q9Plan {
  CUfunction functions_[2]{};
  int device_=-1, b_=0, stride_=0, idx_=0;
  Q9Plan() = default;
 public:
  Q9Plan(const Q9Plan&)=delete;
  Q9Plan& operator=(const Q9Plan&)=delete;
  // The standalone 8192-token profile validates the request bound before submission.
  static int Capacity(int width) {
    const char *v=std::getenv("INFINI_Q9_MAX_SEQUENCE");
    return v && std::string(v)=="8192" ? std::min(width,32) : width;
  }
  static bool Eligible(Tensor q, Tensor k, Tensor v, Tensor l, Tensor t, Tensor y) {
    if(q.size(1)!=1 || q.size(2)!=8 || q.size(3)!=128 || k.size(1)!=256 ||
       k.size(2)!=1 || Capacity(t.size(1))>32 || !t.size(1) || q.size(0)>16 ||
       k.size(0)>8192 || (q.dtype()!=DataType::kBFloat16 && q.dtype()!=DataType::kFloat16)) return false;
    // Unsqueeze may give the new singleton axis a zero stride. This
    // axis has only one address and is never stepped by either kernel.
    for(const auto& z:{q,y}) {
      if(z.size(1)!=1 || z.size(2)!=8 || z.size(3)!=128 || z.stride(3)!=1 ||
         z.stride(2)!=128 || (z.size(0)>1 && z.stride(0)!=1024 && !(z.data()==q.data() && z.stride(0)==1280)) ||
         (reinterpret_cast<uintptr_t>(z.data()) & 15u)) return false;
    }
    for(const auto& z:{k,v,l,t})
      if(!z.IsContiguous() || (reinterpret_cast<uintptr_t>(z.data()) & 15u)) return false;
    return true;
  }
  static std::shared_ptr<Q9Plan> Create(Tensor q,Tensor k,Tensor v,Tensor l,Tensor t,Tensor y) {
    if(!Eligible(q,k,v,l,t,y)) return {};
    auto p=std::shared_ptr<Q9Plan>(new Q9Plan);
    p->b_=q.size(0);p->stride_=t.size(1);p->idx_=q.dtype()==DataType::kBFloat16?2:0;
    if(cudaGetDevice(&p->device_)!=cudaSuccess) return {};
    const unsigned char* images[]={q9_image_0,q9_image_1,q9_image_2,q9_image_3};
    const char* names[]={"split_q9","merge_q9"};
    // One image per worker, device and precision. Keep the handles alive
    // until process exit so that recorded launches never reference an unloaded module.
    if(p->device_<0 || p->device_>=8) return {};
    static thread_local CUmodule modules[8][4]{};
    static thread_local CUfunction functions[8][4]{};
    for(int j=0;j<2;++j) {
      int id=p->idx_+j;
      auto &m=modules[p->device_][id];
      auto &fn=functions[p->device_][id];
      if(!fn && (cuModuleLoadData(&m,images[id])!=CUDA_SUCCESS ||
                 cuModuleGetFunction(&fn,m,names[j])!=CUDA_SUCCESS)) return {};
      p->functions_[j]=fn;
    }
    return p;
  }
  size_t Bytes() const {return size_t(b_)*Capacity(stride_)*4*8*130*sizeof(float);}
  bool Matches(Tensor q,Tensor k,Tensor v,Tensor l,Tensor t,Tensor y) const {
    return Eligible(q,k,v,l,t,y)&&int(q.size(0))==b_&&int(t.size(1))==stride_&&(q.dtype()==DataType::kBFloat16?2:0)==idx_;
  }
  void Run(Tensor q,Tensor k,Tensor v,Tensor l,Tensor t,Tensor y,float scale,void* work,void* stream) const {
    int qstep=b_==1?1024:int(q.stride(0));
    int pages=k.size(0), stride=stride_, splits=Capacity(stride)*4;
    void *qp=q.data(),*kp=k.data(),*vp=v.data(),*lp=l.data(),*tp=t.data(),*yp=y.data(),*aux=nullptr,*profile=nullptr;
    void *ms=static_cast<float*>(work)+size_t(b_)*splits*1024;
    void* args[]={&qp,&kp,&vp,&lp,&tp,&work,&ms,&pages,&stride,&splits,&scale,&qstep,&aux,&profile};
    int shm[]={q9_image_0_shared,q9_image_1_shared,q9_image_2_shared,q9_image_3_shared};
    auto st=reinterpret_cast<CUstream>(stream);
    if(cuLaunchKernel(functions_[0],splits,b_,1,64,1,1,shm[idx_],st,args,nullptr)!=CUDA_SUCCESS)
      throw std::runtime_error("Q9 split launch failed");
    void* merge[]={&work,&ms,&lp,&yp,&splits,&aux,&profile};
    if(cuLaunchKernel(functions_[1],8,b_,4,64,1,1,shm[idx_+1],st,merge,nullptr)!=CUDA_SUCCESS)
      throw std::runtime_error("Q9 merge launch failed");
  }
};
}
