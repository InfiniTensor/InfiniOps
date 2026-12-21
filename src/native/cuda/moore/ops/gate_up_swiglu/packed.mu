#include <mma.h>
#include <musa_runtime.h>

#include <stdexcept>

#include "native/cuda/moore/ops/gate_up_swiglu/packed.h"

namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
namespace w = mtmusa::wmma;
using A = w::fragment<w::matrix_a, 16, 8, 16, BF, w::row_major>;
using B = w::fragment<w::matrix_b, 16, 8, 16, BF, w::col_major>;
using C = w::fragment<w::accumulator, 16, 8, 16, float>;
using V2 = unsigned __attribute__((ext_vector_type(2)));
using V4 = unsigned __attribute__((ext_vector_type(4)));
constexpr int kWidth = internal::PackedGateUp::kReduction;

bool Aligned(Tensor t) {
  return t.data() && reinterpret_cast<uintptr_t>(t.data()) % 16 == 0;
}
bool ValidStorage(Tensor storage, Device device, size_t rows) {
  return device.type() == Device::Type::kMoore && storage.device() == device &&
         storage.dtype() == DataType::kUInt8 && storage.IsContiguous() &&
         Aligned(storage) && rows > 0 && rows <= 65536 && rows % 32 == 0 &&
         storage.shape() ==
             Tensor::Shape{rows, internal::PackedGateUp::kStride};
}
void CheckLaunch() {
  auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}

// Each warp processes four consecutive 8x16 fragments. The sign and low
// 11 bits of an in-range BF16 are sufficient to reproduce it exactly.
// A single exceptional bit pattern selects raw storage for the whole group.
__global__ void Encode(const BF* src, V2* data, unsigned* flags) {
  int row = blockIdx.y, group = blockIdx.x;
  int lane = threadIdx.x % 32;
  unsigned code[2][4];
  V2 original[4];
  bool raw = false;
  // Stage the four fragments in the same compact layout used by WMMA.
  __shared__ __align__(256) BF buf[4][8][16];
  for (int i = 0; i < 4; ++i) {
    if (lane < 16) {
      const BF* tile =
          src + (row * 8 + lane / 2) * kWidth + group * 64 + i * 16;
      *reinterpret_cast<uint4*>(&buf[i][lane / 2][lane % 2 * 8]) =
          *reinterpret_cast<const uint4*>(tile + lane % 2 * 8);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    B f;
#ifdef __MUSA_ARCH__
    w::load_matrix_sync(f, &buf[i][0][0], 16);
#endif
    original[i] = *reinterpret_cast<V2*>(f.x);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      unsigned val = reinterpret_cast<unsigned*>(f.x)[j];
      unsigned lo = val & 0x7fffu, hi = (val >> 16) & 0x7fffu;
      raw |= lo < 0x3580u || lo >= 0x3d80u || hi < 0x3580u || hi >= 0x3d80u;
      code[i / 2][(i % 2) * 2 + j] = val - 0x35803580u;
    }
  }
  raw = __any_sync(0xffffffffu, raw);
  auto* base = data + (row * 128 + group) * 128;
  if (raw) {
#pragma unroll
    for (int i = 0; i < 4; ++i) base[i * 32 + lane] = original[i];
    if (!lane) atomicOr(flags + row * 16 + group / 32, 1u << (group % 32));
  } else {
    V2 p[3];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      unsigned d = code[i][3];
      p[0][i] = code[i][0] | ((d << 11) & 0x78007800u);
      p[1][i] = code[i][1] | ((d << 7) & 0x78007800u);
      p[2][i] =
          code[i][2] | ((d << 3) & 0x38003800u) | ((d >> 1) & 0x40004000u);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) base[i * 32 + lane] = p[i];
  }
}
__device__ __forceinline__ uint4 Unpack(unsigned x, unsigned y, unsigned z) {
  uint4 b;
  b.x = (x & 0x87ff87ffu) + 0x35803580u;
  b.y = (y & 0x87ff87ffu) + 0x35803580u;
  b.z = (z & 0x87ff87ffu) + 0x35803580u;
  b.w = ((x >> 11 & 0x000f000fu) | (y >> 7 & 0x00f000f0u) |
         (z >> 3 & 0x07000700u) | (z << 1 & 0x80008000u)) +
        0x35803580u;
  return b;
}
// Two warps process the gate and up projections for eight output
// channels. Keep the FP32 reduction in shared memory. Round both
// projections to BF16 before applying the activation.
__global__ void Project(const V4* a, const V2* b, const unsigned* flags,
                        BF* out, int N, int m) {
  constexpr int G = 2, Split = 2, groups = 128 / Split;
  const int cols = N / 8;
  const int t = threadIdx.x, l = t % 32, half = t / 32 % 2, z = t / 64,
            h = blockIdx.x + cols * half;
  C d;
  w::fill_fragment(d, 0.f);
  const V4 masks = *reinterpret_cast<const V4*>(flags + h * 16);
  b += h * 128 * 128;
#pragma unroll 1
  for (int step = 0; step < groups; step += G) {
    V2 code[G][4];
    V4 act[G][4];
    bool raw[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
      int id = step + g + z * groups;
      const unsigned mask = id < 64 ? (id < 32 ? masks[0] : masks[1])
                                    : (id < 96 ? masks[2] : masks[3]);
      raw[g] = ((mask >> (id % 32)) & 1u);
      int base = id * 128 + l;
#pragma unroll
      for (int j = 0; j < 4; j++) act[g][j] = a[base + j * 32];
#pragma unroll
      for (int j = 0; j < 3; j++) code[g][j] = b[base + j * 32];

      code[g][3] = b[base + (raw[g] ? 96 : 64)];
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      V2 weight[4];
      if (raw[g]) {
#pragma unroll
        for (int j = 0; j < 4; j++) weight[j] = code[g][j];
      } else {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          uint4 v = Unpack(code[g][0][i], code[g][1][i], code[g][2][i]);
          weight[2 * i] = V2{v.x, v.y};
          weight[2 * i + 1] = V2{v.z, v.w};
        }
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        A ax;
        B bx;
        *reinterpret_cast<V4*>(ax.x) = act[g][j];
        *reinterpret_cast<V2*>(bx.x) = weight[j];
        w::mma_sync(d, ax, bx, d);
      }
    }
  }
  __shared__ __align__(256) float sm[Split][2][128];
  w::store_matrix_sync(&sm[z][half][0], d, 8, w::mem_row_major);
  __syncthreads();
#pragma unroll
  for (int start = 0; start < 128; start += 64 * Split) {
    int u = start + t;
    if (u < m * 8) {
      float g = sm[0][0][u], v = sm[0][1][u];
#pragma unroll
      for (int j = 1; j < Split; j++) {
        g += sm[j][0][u];
        v += sm[j][1][u];
      }
      g = __bfloat162float(__float2bfloat16_rn(g));
      v = __bfloat162float(__float2bfloat16_rn(v));
      float sig = __frcp_rn(__fadd_rn(1.f, __expf(-g)));
      out[(u / 8) * N + blockIdx.x * 8 + u % 8] =
          __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, sig), v));
    }
  }
}

__global__ void PrepareInput(const BF* a, V4* p, int m, int k) {
  __shared__ __align__(256) BF buf[4][16][16];
  int t = threadIdx.x, warp = t / 32, lane = t % 32;
  int row = lane / 2, col = lane % 2 * 8, start = blockIdx.x * 64 + warp * 16;
  *reinterpret_cast<uint4*>(&buf[warp][row][col]) =
      row < m ? *reinterpret_cast<const uint4*>(a + row * k + start + col)
              : uint4{};
  __syncthreads();
  A f;
#ifdef __MUSA_ARCH__
  w::load_matrix_sync(f, &buf[warp][0][0], 16);
#endif
  p[blockIdx.x * 128 + t] = *reinterpret_cast<V4*>(f.x);
}
}  // namespace

void internal::PackedGateUp::Prepare(Tensor source, Tensor storage,
                                     void* stream) {
  if (source.ndim() != 2 || source.size(1) != kWidth ||
      source.dtype() != DataType::kBFloat16 || !source.IsContiguous() ||
      !Aligned(source) ||
      !ValidStorage(storage, source.device(), source.size(0)) ||
      source.data() == storage.data())
    throw std::invalid_argument("Invalid BF16 gate/up weight layout");
  const int rows = source.size(0);
  auto data = static_cast<V2*>(storage.data());
  auto flags = reinterpret_cast<unsigned*>(data + rows * kWidth / 4);
  auto s = static_cast<musaStream_t>(stream);
  auto status = musaMemsetAsync(flags, 0, rows * 8, s);
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
  Encode<<<dim3(128, rows / 8), 32, 0, s>>>(
      static_cast<const BF*>(source.data()), data, flags);
  CheckLaunch();
}

bool Operator<internal::GateUpSwiglu, Device::Type::kMoore, 1>::supports(
    Tensor input, Tensor weight, Tensor out) {
  return input.ndim() == 2 && out.ndim() == 2 && input.size(0) >= 1 &&
         input.size(0) <= 16 && out.size(0) == input.size(0) &&
         input.size(1) == kWidth && out.size(1) <= 32768 &&
         out.device() == input.device() &&
         input.dtype() == DataType::kBFloat16 && out.dtype() == input.dtype() &&
         input.IsContiguous() && out.IsContiguous() && Aligned(input) &&
         Aligned(out) && ValidStorage(weight, input.device(), out.size(1) * 2);
}

void Operator<internal::GateUpSwiglu, Device::Type::kMoore, 1>::operator()(
    Tensor input, Tensor weight, Tensor out) const {
  if (!supports(input, weight, out) || !workspace_ ||
      workspace_size_in_bytes_ < workspace_size_in_bytes() ||
      (reinterpret_cast<uintptr_t>(workspace_) & 15u))
    throw std::invalid_argument("Invalid packed gate/up buffers");
  const int n = out.size(1) * 2, m = input.size(0);
  auto data = static_cast<const V2*>(weight.data());
  auto flags = reinterpret_cast<const unsigned*>(data + n * kWidth / 4);
  auto a = static_cast<V4*>(workspace_);
  auto s = static_cast<musaStream_t>(stream_);
  PrepareInput<<<kWidth / 64, 128, 0, s>>>(static_cast<const BF*>(input.data()),
                                           a, m, kWidth);
  CheckLaunch();
  Project<<<n / 16, 128, 0, s>>>(a, data, flags, static_cast<BF*>(out.data()),
                                 n / 2, m);
  CheckLaunch();
}
}  // namespace infini::ops
