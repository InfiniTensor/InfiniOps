#include <infiniccl/comm.h>
#include "bridge.hpp"
#include "provider.hpp"
#include <c10/cuda/CUDAGuard.h>
namespace infini::ops::mars::dspark::bridge {
std::shared_ptr<void> acquire(int);
struct Scope {
    c10::InferenceMode guard;
    c10::cuda::CUDAStreamGuard stream;
    std::shared_ptr<void> owner;
    void *handle;
    Scope(void *s,View v):stream(c10::cuda::getStreamFromExternal((cudaStream_t)s,v.device)),owner(acquire(v.device)),handle(owner.get()){}
    Scope(void *s,const List& l):Scope(s,l.at(0)){}
};
static T wrap(View v){
    constexpr at::ScalarType types[]={at::kFloat,at::kBFloat16,at::kChar,at::kInt,at::kLong,at::kHalf};
    TORCH_CHECK(v.device==c10::cuda::current_device());
    return at::from_blob(v.data,{v.shape,v.ndim},{v.stride,v.ndim},at::TensorOptions().dtype(types[v.type]).device(at::kCUDA,v.device));
}
static V wrap(const List& l){
    V tensors;tensors.reserve(l.size());
    for(auto v:l)tensors.emplace_back(wrap(v));
    return tensors;
}
}
