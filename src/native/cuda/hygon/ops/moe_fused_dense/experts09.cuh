// Keep the eight additions in route order. Interleave independent
// channel pairs and load all eight routes before reducing them.
template <class T>
__global__ void sum_top8_q9(const T *__restrict__ src, T *__restrict__ dst) {
    const int col=(blockIdx.x*blockDim.x+threadIdx.x)*2;
    const int row=blockIdx.y;
    struct alignas(4) Pair { T x,y; };
    Pair lanes[8];
    #pragma unroll
    for (int r=0;r<8;r++) {
        const T* addr=src+((row*8+r)*4096+col);
        lanes[r]=*reinterpret_cast<const Pair*>(addr);
    }
    float x=0.f,y=0.f;
    #pragma unroll
    for (int r=0;r<8;r++) {
        x += Convert::template Cast<float>(lanes[r].x);
        y += Convert::template Cast<float>(lanes[r].y);
    }
    auto result=Pair{Convert::template Cast<T>(x),Convert::template Cast<T>(y)};
    *reinterpret_cast<Pair*>(dst+row*4096+col)=result;
}
#include "split09_images.h"
struct Split9 {
    CUmodule m{};
    CUfunction fn{};
    void launch(int id,int groups,void **args,cudaStream_t stream) {
#define SPL9(s) spl9_0##s,spl9_1##s,spl9_2##s,spl9_3##s,spl9_4##s,spl9_5##s,spl9_6##s,spl9_7##s
        const unsigned char *images[]={SPL9()};
        const int sm[]={SPL9(_sm)},nx[]={SPL9(_nx)},nt[]={SPL9(_nt)},nz[]={SPL9(_nz)};
#undef SPL9
        if (!fn && (cuModuleLoadData(&m,images[id])!=CUDA_SUCCESS ||
            cuModuleGetFunction(&fn,m,id%2 ? "moe9_silu" : "moe9_partial")!=CUDA_SUCCESS))
            throw std::runtime_error("Expert split module unavailable");
        const int a=id%2 ? groups*3 : nx[id];
        const int b=id%2 ? 1 : groups;
        const int c=id%2 ? 1 : nz[id];
        if (cuLaunchKernel(fn,a,b,c,nt[id],1,1,sm[id],reinterpret_cast<CUstream>(stream),args,nullptr)!=CUDA_SUCCESS)
            throw std::runtime_error("Expert split launch failed");
    }
};
// Modules are loaded on the worker's own device during eager warmup.
// Per-device cache lives for this benchmark process, including all graph replays.
#include "experts09_images.h"
struct Projection9 {
    CUmodule module{};
    CUfunction fn{};
    void launch(int id,int groups,void **args,cudaStream_t stream) {
#define EXP9_LIST(s) proj9_0##s,proj9_1##s,proj9_2##s,proj9_3##s,proj9_4##s,proj9_5##s,proj9_6##s,proj9_7##s
        const unsigned char *images[]={EXP9_LIST()};
        const int sm[]={EXP9_LIST(_sm)}, nx[]={EXP9_LIST(_nx)},nt[]={EXP9_LIST(_nt)};
#undef EXP9_LIST
        if (!fn && (cuModuleLoadData(&module,images[id])!=CUDA_SUCCESS ||
            cuModuleGetFunction(&fn,module,id%2 ? "moe9_down" : "moe9_gate")!=CUDA_SUCCESS))
            throw std::runtime_error("Qwen TP8 expert module unavailable");
        if (cuLaunchKernel(fn,nx[id],groups,1,nt[id],1,1,sm[id],reinterpret_cast<CUstream>(stream),args,nullptr)!=CUDA_SUCCESS)
            throw std::runtime_error("Qwen TP8 expert launch failed");
    }
};
template<class T>
void project9(Tensor x,Tensor w13,Tensor w2,Tensor weights,Tensor sorted, Tensor experts,Tensor total,
              int pairs,int groups,T *a,T *partial,cudaStream_t stream) {
    void *in=x.data(),*w=w13.data(),*down=w2.data(),*p=weights.data();
    void *ids=sorted.data(),*e=experts.data(),*nn=total.data(),*scratch=nullptr,*prof=nullptr;
    void *gateargs[]={&in,&w,&ids,&e,&nn,&a,&pairs,&scratch,&prof};
    void *downargs[]={&a,&down,&ids,&e,&nn,&p,&partial,&pairs,&scratch,&prof};
    const int id=(x.dtype()==DataType::kBFloat16?4:0)+(pairs<=128?0:2);
    int device=0;
    check(cudaGetDevice(&device));
    static thread_local Projection9 cache[8][8];
    if(device<0 || device>=8) throw std::runtime_error("Qwen TP8 device ID invalid");
    if(pairs<=32) {
        // Reuse the FP16/BF16 down-projection buffer during the gate phase.
        static_assert(384*4*sizeof(float)<=4096*sizeof(T));
        static thread_local Split9 split[8][8];
        int which=(x.dtype()==DataType::kBFloat16?4:0)+(pairs<=32?0:2);
        void *partargs[]={&in,&w,&ids,&e,&nn,&partial,&pairs,&scratch,&prof};
        void *actargs[]={&partial,&a,&scratch,&prof};
        split[device][which].launch(which,groups,partargs,stream);
        split[device][which+1].launch(which+1,pairs,actargs,stream);
    } else cache[device][id].launch(id,groups,gateargs,stream);
    cache[device][id+1].launch(id+1,groups,downargs,stream);
}
