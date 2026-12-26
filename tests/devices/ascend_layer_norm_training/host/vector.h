// Synchronous instruction model for these two leaves only. No timing or device claims.
#pragma once
#include <infini/rt.h>
#include <cmath>
#include <vector>
#define __aicore__
#define __global__ inline
#define __gm__
#define GM_ADDR void *
using half = infini::rt::Float16;
using bfloat16_t = infini::rt::BFloat16;
namespace AscendC {
inline int idx, blocks;
inline int GetBlockNum() { return blocks; }
inline int GetBlockIdx() { return idx; }
enum { PIPE_ALL, PIPE_V };
template<int> void PipeBarrier() {}
enum class RoundMode { CAST_RINT, CAST_NONE };
enum class TPosition { VECCALC };
struct DataCopyExtParams { uint16_t count; uint32_t len, src, dst, flags; };
template<class T> struct DataCopyPadExtParams { bool fill; int left, right, value; };
template<class T> struct LocalTensor {
  T *p;
  LocalTensor operator[](size_t i) const { return {p + i}; }
  T GetValue(int i) const { return p[i]; }
  void SetValue(int i, T x) { p[i] = x; }
  template<class U> LocalTensor<U> ReinterpretCast() const { return {reinterpret_cast<U *>(p)}; }
};
template<class T> struct GlobalTensor {
  T *p;
  void SetGlobalBuffer(T *x) { p = x; }
  GlobalTensor operator[](size_t i) const { return {p + i}; }
};
template<TPosition> struct TBuf {
  std::vector<float> storage;
  template<class T> LocalTensor<T> Get() { return {reinterpret_cast<T *>(storage.data())}; }
};
struct TPipe {
  template<class B> void InitBuffer(B &b, size_t bytes) { b.storage.resize(bytes / 4, NAN); }
};
template<class T>
void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams p, DataCopyPadExtParams<T>) {
  for (int i = 0; i < p.count; ++i)
    std::memcpy(dst.p + i * ((p.len + 31) / 32 + p.dst) * 32 / sizeof(T),
                src.p + i * (p.len + p.src) / sizeof(T), p.len);
}
template<class T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams p) {
  std::memcpy(dst.p, src.p, p.len);
}
using V = LocalTensor<float>;
inline void DataCopy(GlobalTensor<float> dst, V src, int n) { std::memcpy(dst.p, src.p, n * 4); }
template<class T> void Cast(V dst, LocalTensor<T> src, RoundMode, int n) {
  for (int i = 0; i < n; ++i) dst.p[i] = src.p[i].ToFloat();
}
template<class T> void Cast(LocalTensor<T> dst, V src, RoundMode, int n) {
  for (int i = 0; i < n; ++i) dst.p[i] = T::FromFloat(src.p[i]);
}
inline void Duplicate(V d, float x, int n) { std::fill_n(d.p, n, x); }
inline void Sqrt(V d, V x, int n) { for (int i=0;i<n;++i) d.p[i] = std::sqrt(x.p[i]); }
inline void ReduceSum(V d, V x, V work, int n) {
  std::copy_n(x.p, n, work.p);
  while (n > 1) {
    for (int j = 0; j < n / 2; ++j) work.p[j] += work.p[j + (n + 1) / 2];
    n = (n + 1) / 2;
  }
  *d.p = *work.p;
}
inline void Adds(V d,V x,float a,int n) { for (int i=0;i<n;++i) d.p[i]=x.p[i]+a; }
inline void Muls(V d,V x,float a,int n) { for (int i=0;i<n;++i) d.p[i]=x.p[i]*a; }
inline void Add(V d,V x,V y,int n) { for (int i=0;i<n;++i) d.p[i]=x.p[i]+y.p[i]; }
inline void Sub(V d,V x,V y,int n) { for (int i=0;i<n;++i) d.p[i]=x.p[i]-y.p[i]; }
inline void Mul(V d,V x,V y,int n) { for (int i=0;i<n;++i) d.p[i]=x.p[i]*y.p[i]; }
} // namespace AscendC
