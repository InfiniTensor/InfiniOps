#include "launch.h"
#include <cmath>
#include <stdexcept>

namespace {
__global__ void pool(const float *in, float *out, std::int64_t *indices, int planes,
                     int h, int w, int oh, int ow, int kh, int kw, int sh, int sw,
                     int ph, int pw, bool average) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=planes*oh*ow) return;
  int plane=i/(oh*ow), row=(i/ow)%oh, col=i%ow;
  float v=average ? 0.0f : -INFINITY;
  std::int64_t winner=-1;
  for(int y=row*sh-ph; y<row*sh-ph+kh; ++y) {
    for(int x=col*sw-pw; x<col*sw-pw+kw; ++x) {
      if(y<0 || x<0 || y>=h || x>=w) continue;
      float a=in[plane*h*w+y*w+x];
      if(average) v+=a;
      else if(winner<0 || a>v || isnan(a)) {v=a; winner=static_cast<std::int64_t>(y)*w+x;}
    }
  }
  out[i]=average ? v/(h*w) : v;
  if(indices) indices[i]=winner;
}
}
void launch_pool(const float *in, float *out, std::int64_t *idx, int planes, int h,
                 int w, int oh, int ow, int kh, int kw, int sh, int sw, int ph,
                 int pw, bool average, cudaStream_t stream) {
  int n=planes*oh*ow;
  pool<<<(n+255)/256,256,0,stream>>>(in,out,idx,planes,h,w,oh,ow,kh,kw,sh,sw,ph,pw,average);
  if(cudaGetLastError()!=cudaSuccess) throw std::runtime_error("CUDA vision pooling launch failed");
}
