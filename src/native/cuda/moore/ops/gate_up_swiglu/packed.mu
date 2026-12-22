#include <tuple>

#include "base/moore_capture_sequence.h"
#include "native/cuda/moore/ops/gate_up_swiglu/packed.h"
#include "native/cuda/moore/ops/musa_fused_allreduce_residual_rms_norm_no_raw/kernel.h"
#include "native/cuda/moore/packed_projection.cuh"

namespace infini::ops {
namespace {
bool ValidStorage(Tensor storage, Device device, size_t rows) {
  return device.type() == Device::Type::kMoore && storage.device() == device &&
         storage.dtype() == DataType::kUInt8 && storage.IsContiguous() &&
         Aligned(storage) && rows > 0 && rows <= 65536 && rows % 32 == 0 &&
         storage.shape() ==
             Tensor::Shape{rows, internal::PackedGateUp::kStride};
}
// Two warps process the gate and up projections for eight output
// channels. Keep the FP32 reduction in shared memory. Round both
// projections to BF16 before applying the activation.
template <bool Tiled>
__global__ void Project(const V4* a, const V2* b, const unsigned* flags,
                        BF* out, int N, int m, int stride) {
  constexpr int Split = 2;
  const int cols = N / 8;
  const int t = threadIdx.x, l = t % 32, half = t / 32 % 2, z = t / 64,
            h = blockIdx.x + cols * half;
  // Fill entire padding fragments, including the reserved tail, on
  // every invocation. No initialization of the intermediate is assumed.
  if constexpr (Tiled) {
    if (blockIdx.x >= cols) {
      int offset = blockIdx.x * 128 + t;
      if (offset < 16 * stride) out[offset] = __float2bfloat16_rn(0.f);
      return;
    }
  }
  C d = Accumulate<128>(a, b, flags, h, l, z, 128);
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
      int index = (u / 8) * N + blockIdx.x * 8 + u % 8;
      if constexpr (Tiled) {
        int row = u / 8, col = blockIdx.x % 2 * 8 + u % 8;
        index = blockIdx.x / 2 * 256 + (row % 8 * 4 + col % 8 / 2) * 8 +
                (row / 8) * 4 + (col / 8) * 2 + col % 2;
      }
      out[index] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, sig), v));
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
void ProjectTiles(Tensor weight, Tensor out, const V4* a, musaStream_t stream) {
  const int n = weight.size(0);
  auto data = static_cast<const V2*>(weight.data());
  auto flags = reinterpret_cast<const unsigned*>(data + n * kWidth / 4);
  Project<true><<<(out.size(1) + 7) / 8, 128, 0, stream>>>(
      a, data, flags, static_cast<BF*>(out.data()), n / 2, 16, out.size(1));
  CheckLaunch();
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
      static_cast<const BF*>(source.data()), data, flags, kWidth, 128);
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
  Project<false><<<n / 16, 128, 0, s>>>(
      a, data, flags, static_cast<BF*>(out.data()), n / 2, m, n / 2);
  CheckLaunch();
}

bool Operator<internal::GateUpSwiglu, Device::Type::kMoore, 2>::supports(
    Tensor input, Tensor weight, Tensor out) {
  using Layout = internal::PackedDownConfig;
  return input.ndim() == 2 && input.size(0) > 0 && input.size(0) <= 16 &&
         input.size(1) == kWidth && weight.ndim() == 2 &&
         weight.size(0) <= Layout::kMaxChannels * 2 &&
         out.shape() == Tensor::Shape{16, Layout::Width(weight.size(0) / 2)} &&
         out.device() == input.device() &&
         input.dtype() == DataType::kBFloat16 && out.dtype() == input.dtype() &&
         input.IsContiguous() && out.IsContiguous() && Aligned(input) &&
         Aligned(out) && ValidStorage(weight, input.device(), weight.size(0));
}
void Operator<internal::GateUpSwiglu, Device::Type::kMoore, 2>::operator()(
    Tensor input, Tensor weight, Tensor out) const {
  if (!supports(input, weight, out) || !workspace_ ||
      workspace_size_in_bytes_ < workspace_size_in_bytes() ||
      (reinterpret_cast<uintptr_t>(workspace_) & 15u))
    throw std::invalid_argument("Invalid tiled gate/up buffers");
  auto a = static_cast<V4*>(workspace_);
  auto stream = static_cast<musaStream_t>(stream_);
  PrepareInput<<<kWidth / 64, 128, 0, stream>>>(
      static_cast<const BF*>(input.data()), a, input.size(0), kWidth);
  CheckLaunch();
  ProjectTiles(weight, out, a, stream);
}

bool moore_capture::TryLowerGate(const std::any& first, const std::any& second,
                                 void* scratch, void* stream) {
  using NormArgs =
      std::tuple<Tensor, Tensor, Tensor, float, int64_t, Tensor, Tensor>;
  using GateArgs = std::tuple<Tensor, Tensor, Tensor>;
  using Norm =
      Operator<MusaFusedAllreduceResidualRmsNormNoRaw, Device::Type::kMoore>;
  using Gate = Operator<internal::GateUpSwiglu, Device::Type::kMoore, 2>;
  static_assert(kScratch >= 16 * kWidth * sizeof(BF));
  auto norm = std::any_cast<NormArgs>(&first);
  auto gate = std::any_cast<GateArgs>(&second);
  if (!norm || !gate || !scratch ||
      (reinterpret_cast<uintptr_t>(scratch) & 15u))
    return false;

  auto [input, residual, gamma, eps, id, normalized, updated] = *norm;
  const auto& [x, weight, out] = *gate;
  if (x.data() != normalized.data() || x.device() != normalized.device() ||
      !Gate::supports(x, weight, out) || x.size(0) != 16 ||
      x.shape() != normalized.shape() || !std::apply(Norm::supports, *norm))
    return false;
  const auto group = std::apply(Norm::Validate, *norm);
  if (!group.defer_release) return false;
  peer_rms::Launch(input.data(), residual.data(), gamma.data(), eps, group,
                   input.size(0), normalized.data(), updated.data(), stream,
                   scratch);
  ProjectTiles(weight, out, static_cast<const V4*>(scratch),
               static_cast<musaStream_t>(stream));
  return true;
}
}  // namespace infini::ops
