// Qwen TP8 decode. Aligned 16-byte transfers, eight values per load.
template<typename T> struct alignas(16) Vec8Q9 { T e[8]; };

template<class T>
__global__ void q9_gate_up(const T *__restrict__ hidden, const T *__restrict__ weights,
                           const int *__restrict__ idx, T *__restrict__ out) {
    const int p=blockIdx.y, lid=threadIdx.x%64;
    const int j=blockIdx.x*4 + threadIdx.x/64;
    const int e=idx[p];
    if(e<0) { if(!lid) out[p*192+j]=Convert::template Cast<T>(0.f); return; }
    auto x=reinterpret_cast<const Vec8Q9<T>*>(hidden+(p/8)*4096);
    auto g=reinterpret_cast<const Vec8Q9<T>*>(weights+(e*384+j)*4096);
    auto u=g+192*512;
    float a=0.f,b=0.f;
#pragma unroll 4
    for(int j=0;j<8;++j) {
        auto xi=x[j*64+lid], gi=g[j*64+lid], ui=u[j*64+lid];
#pragma unroll
        for(int i=0;i<8;++i) {
            float v=Convert::template Cast<float>(xi.e[i]);
            a=fmaf(v,Convert::template Cast<float>(gi.e[i]),a);
            b=fmaf(v,Convert::template Cast<float>(ui.e[i]),b);
        }
    }
    a=reduce_wave(a); b=reduce_wave(b);
    if(!lid) {
        a=Convert::template Cast<float>(Convert::template Cast<T>(a));
        b=Convert::template Cast<float>(Convert::template Cast<T>(b));
        out[p*192+j]=Convert::template Cast<T>(a/(1.f+expf(-a))*b);
    }
}
template<class T>
__global__ void q9_down(const T *__restrict__ x,const T *__restrict__ w,
                       const int *__restrict__ idx,const float *__restrict__ prob,T *__restrict__ out) {
    const int p=blockIdx.y, lid=threadIdx.x%8;
    const int j=blockIdx.x*32+threadIdx.x/8;
    const int e=idx[p];
    if(e<0) { if(!lid) out[p*4096+j]=Convert::template Cast<T>(0.f); return; }
    auto a=reinterpret_cast<const Vec8Q9<T>*>(x+p*192);
    auto b=reinterpret_cast<const Vec8Q9<T>*>(w+(e*4096+j)*192);
    float sum=0.f;
#pragma unroll
    for(int i=0;i<3;++i) {
        auto r=a[i*8+lid], z=b[i*8+lid];
#pragma unroll
        for(int k=0;k<8;++k)
            sum=fmaf(Convert::template Cast<float>(r.e[k]),Convert::template Cast<float>(z.e[k]),sum);
    }
#pragma unroll
    for(int n=4;n;n/=2)sum+=__shfl_down_sync(0xffffffffffffffffull,sum,n,8);
    if(!lid)out[p*4096+j]=Convert::template Cast<T>(sum*prob[p]);
}
