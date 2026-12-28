#include <cuda_runtime.h>
#include <cstdint>
#include "../../../../../common/gpu/cast.h"

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
// Coordinates are shared by both operands, even when their physical order
// differs. Ignore singleton axes and keep all storage offsets in Size.
struct Plane {
  unsigned rows, cols;
  Size x_row, y_step, x_plane, y_plane;
};

template<class X, class Y>
__global__ void cast_rows(const X *x, Y *y, Plane p) {
  const unsigned r = blockIdx.y * 4 + threadIdx.y;
  if (r >= p.rows) return;
  const Size i = blockIdx.z * p.x_plane + r * p.x_row;
  const Size j = blockIdx.z * p.y_plane + r * p.y_step;
  const unsigned c = blockIdx.x * 256 + threadIdx.x;
#pragma unroll
  for (unsigned k = 0; k < 256; k += 64)
    if (c + k < p.cols) y[j + c + k] = Y(float(x[i + c + k]));
}

template<class X, class Y>
__global__ void cast_transpose(const X *x, Y *y, Plane p) {
  __shared__ float tile[32][33];
  const unsigned r = blockIdx.y * 32, c = blockIdx.x * 32;
  const unsigned u = threadIdx.x, v = threadIdx.y;
#pragma unroll
  for (unsigned k = 0; k < 32; k += 8)
    if (r + v + k < p.rows && c + u < p.cols)
      tile[v + k][u] = float(x[blockIdx.z * p.x_plane + (r + v + k) * p.x_row + c + u]);
  __syncthreads();
  // The write predicate is the read predicate with tile coordinates swapped.
#pragma unroll
  for (unsigned k = 0; k < 32; k += 8)
    if (r + u < p.rows && c + v + k < p.cols)
      y[blockIdx.z * p.y_plane + (c + v + k) * p.y_step + r + u] = Y(tile[u][v + k]);
}

template<class X, class Y>
bool launch_planes(const Tensor &x, const Tensor &y, Stream stream) {
  if (x.shape() != y.shape()) return false;
  const Size rank = x.ndim();
  Size col = rank, out_col = rank;
  for (Size d = 0; d < rank; ++d) {
    if (x.size(d) == 1) continue;
    if (!x.stride(d)) return false;
    if (x.stride(d) == 1) col = d;
    if (y.stride(d) == 1) out_col = d;
  }
  if (col == rank || out_col == rank) return false;
  const bool transpose = col != out_col;
  Size row = transpose ? out_col : rank, batch = rank;
  for (Size d = rank; d-- > 0;) {
    if (x.size(d) == 1 || d == col || d == row) continue;
    if (row == rank) row = d;
    else if (batch == rank) batch = d;
    else return false;
  }
  // Short inner spans waste most of a wave or a transpose tile.
  if (row == rank || x.size(col) < 64 || x.size(row) < (transpose ? 32u : 4u))
    return false;
  const Size planes = batch == rank ? 1 : x.size(batch);
  if (planes > 65535 || x.size(row) > 4 * 65535) return false;
  Plane p{unsigned(x.size(row)), unsigned(x.size(col)), Size(x.stride(row)),
          Size(y.stride(transpose ? col : row)), batch == rank ? 0 : Size(x.stride(batch)),
          batch == rank ? 0 : Size(y.stride(batch))};
  auto src = static_cast<const X *>(x.data());
  auto dst = static_cast<Y *>(const_cast<void *>(y.data()));
  if (transpose) {
    dim3 grid((p.cols + 31) / 32, (p.rows + 31) / 32, planes);
    cast_transpose<<<grid, dim3(32, 8), 0, stream>>>(src, dst, p);
  } else {
    dim3 grid((p.cols + 255) / 256, (p.rows + 3) / 4, planes);
    cast_rows<<<grid, dim3(64, 4), 0, stream>>>(src, dst, p);
  }
  check_launch();
  return true;
}

// DP row pack: bind one wave group to one rank, vectorize the contiguous
// inner span. Offsets are in elements, including for the wide root group.
using PackedBF = unsigned short __attribute__((ext_vector_type(4)));
using PackedF = float __attribute__((ext_vector_type(4)));
__global__ void widen_dp_rows(const PackedBF *x, PackedF *y, Size width, Size pitch) {
  const Size row=blockIdx.y;
  for (Size c=Size(blockIdx.x)*blockDim.x+threadIdx.x; c<width;
       c+=Size(blockDim.x)*gridDim.x) {
    auto raw=x[row*width+c];
    PackedF result;
#pragma unroll
    for (int i=0;i<4;++i) result[i]=__uint_as_float(unsigned(raw[i])<<16);
    y[row*pitch+c]=result;
  }
}

struct HygonCast final : FloatingKernel<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto support = Native::supports(ctx, a, v);
    if (!support) return support;
    int owner = -1;
    if (ctx.device.type() != Device::Type::kHygon ||
        (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index())))
      return Support::No("Hygon strided Cast requires a stream on the active device");
    return support;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
#ifdef INFINIOPS_HYGON_CAST_PLANES
    const auto &src=a.input, &dst=a.out;
    if (src.ndim()==2 && dst.ndim()==2 && src.shape()==dst.shape() &&
        src.dtype()==DataType::kBFloat16 && dst.dtype()==DataType::kFloat32 &&
        src.size(0)==8 && src.size(1)>=65536 && src.size(1)%4==0 &&
        src.stride(0)==Tensor::Stride(src.size(1)) && src.stride(1)==1 &&
        dst.stride(1)==1 && dst.stride(0)>=Tensor::Stride(dst.size(1)) &&
        dst.stride(0)%4==0 && reinterpret_cast<std::uintptr_t>(src.data())%8==0 &&
        reinterpret_cast<std::uintptr_t>(dst.data())%16==0) {
      const Size width=src.size(1)/4;
      const dim3 grid(width>=256*512 ? 512u : unsigned((width+255)/256),8);
      widen_dp_rows<<<grid,256,0,static_cast<Stream>(ctx.stream)>>>(
          static_cast<const PackedBF*>(src.data()),
          static_cast<PackedF*>(const_cast<void*>(dst.data())),width,Size(dst.stride(0))/4);
      check_launch();
      return;
    }
    const Size n = a.out.numel();
    // Bound all tile coordinates before narrowing. The default contiguous
    // provider takes precedence over this domain.
    if (n >= 65536 && n <= (Size(1) << 28)) {
      const auto stream = static_cast<Stream>(ctx.stream);
      const auto from = a.input.dtype(), to = a.out.dtype();
      if (from == DataType::kBFloat16 && to == DataType::kFloat32 &&
          launch_planes<BFloat, float>(a.input, a.out, stream)) return;
      if (from == DataType::kFloat32 && to == DataType::kBFloat16 &&
          launch_planes<float, BFloat>(a.input, a.out, stream)) return;
    }
#endif
    Native{}.execute(ctx, a, v);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, HygonCast)
