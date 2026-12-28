#pragma once

// Included by the MACA Add and Mul providers, after the native declarations.
namespace infini::ops::metax_plane {
using T = __maca_bfloat16;
struct Plane {
  Tensor::Stride head, row;
};
template<class Op>
__global__ void packed128(T *out,const T *x,const T *y,
                          Plane dst,Plane lhs,Plane rhs,unsigned rows,Op op) {
  const unsigned h=blockIdx.y;
  const unsigned r=blockIdx.x*16+(threadIdx.x>>4);
  if (r>=rows) return;
  const unsigned c=(threadIdx.x&15)*8;
  alignas(16) T a[8],b[8];
  __builtin_memcpy(a,__builtin_assume_aligned(x+h*lhs.head+r*lhs.row+c,16),16);
  __builtin_memcpy(b,__builtin_assume_aligned(y+h*rhs.head+r*rhs.row+c,16),16);
#pragma unroll
  for(unsigned i=0;i<8;i++) a[i]=op(a[i],b[i]);
  __builtin_memcpy(__builtin_assume_aligned(out+h*dst.head+r*dst.row+c,16),a,16);
}
template<class Args,class Op>
bool run(mcStream_t stream,const Args &a, Op op) {
  const auto &o=a.out;
  if (o.dtype()!=DataType::kBFloat16 || o.ndim()!=4 || o.size(0)!=1 ||
      o.size(3)!=128 || !o.numel() || o.numel()>0x7fffffffU || o.size(1)>65535 ||
      o.data()==a.input.data() || o.data()==a.other.data()) return false;
  const auto eligible=[](const Tensor &t) {
    return t.dtype()==DataType::kBFloat16 && t.ndim()==4 && t.size(3)==128 && t.stride(3)==1 &&
           t.stride(1)>=0 && t.stride(2)>=0 &&
           t.stride(1)%8==0 && t.stride(2)%8==0 && !(reinterpret_cast<std::uintptr_t>(t.data())%16);
  };
  if (!eligible(o)||!eligible(a.input)||!eligible(a.other)) return false;
  const auto plane=[](const Tensor &t) {
    return Plane{t.size(1)==1 ? 0 : t.stride(1),t.size(2)==1 ? 0 : t.stride(2)};
  };
  const unsigned rows=o.size(2);
  const dim3 grid((rows+15)/16,o.size(1));
  packed128<<<grid,256,0,stream>>>(static_cast<T *>(const_cast<void *>(o.data())),
      static_cast<const T *>(a.input.data()),static_cast<const T *>(a.other.data()),
      plane(o),plane(a.input),plane(a.other),rows,op);
  return true;
}
} // namespace infini::ops::metax_plane
