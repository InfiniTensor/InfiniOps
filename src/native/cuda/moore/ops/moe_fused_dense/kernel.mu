#include "native/cuda/moore/ops/moe_fused_dense/kernel.h"

#include <mudnn_xmma.h>
#include <musa_runtime.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/ops/silu_and_mul/kernel.cuh"

namespace infini::ops {
namespace {

namespace dnn = musa::dnn;
constexpr auto kDevice = Device::Type::kMoore;
constexpr int kThreads = 256;

void Check(musaError_t status) {
  if (status != musaSuccess) throw std::runtime_error(musaGetErrorString(status));
}

void Check(dnn::Status status) {
  if (status != dnn::Status::SUCCESS) {
    throw std::runtime_error("Moore MoeFusedDense muDNN error " +
                             std::to_string(int(status)));
  }
}

size_t Aligned(size_t bytes) { return (bytes + 255) & ~size_t{255}; }

struct ExpertRows {
  size_t expert;
  size_t start;
  size_t count;
};

template <typename T>
__global__ void Pack(const T* hidden, const int32_t* sorted, T* packed,
                     int32_t* inverse, size_t routes, size_t topk,
                     size_t width) {
  const size_t row = blockIdx.x;
  const int32_t route = sorted[row];
  const bool valid = route >= 0 && size_t(route) < routes;
  if (valid && threadIdx.x == 0) inverse[route] = row;
  for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
    packed[row * width + col] =
        valid ? hidden[(size_t(route) / topk) * width + col] : T{};
  }
}

template <typename T>
__global__ void Combine(const T* packed, const int32_t* inverse,
                        const float* weights, T* output, size_t topk,
                        size_t width) {
  const size_t token = blockIdx.x;
  for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
    float result = 0;
    for (size_t route = token * topk; route < (token + 1) * topk; ++route) {
      const auto row = inverse[route];
      if (row >= 0) {
        result += weights[route] *
                  Caster<kDevice>::template Cast<float>(packed[row * width + col]);
      }
    }
    output[token * width + col] = Caster<kDevice>::template Cast<T>(result);
  }
}

template <typename T>
void Project(dnn::Handle& handle, const dnn::GroupedMatMul& gemm,
             const std::vector<ExpertRows>& groups, const T* input,
             const T* weight, const T* bias, T* output, int64_t in_width,
             int64_t out_width, dnn::Tensor::Type type) {
  std::vector<dnn::Tensor> a(groups.size()), b(groups.size()), c(groups.size());
  std::vector<dnn::Tensor> biases(bias ? groups.size() : 0);
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto& group = groups[i];
    const auto rows = static_cast<int64_t>(group.count);
    a[i].SetType(type);
    a[i].SetAddr(const_cast<T*>(input + group.start * in_width));
    Check(a[i].SetNdInfo({rows, in_width}));
    b[i].SetType(type);
    b[i].SetAddr(const_cast<T*>(weight + group.expert * out_width * in_width));
    Check(b[i].SetNdInfo({out_width, in_width}));
    c[i].SetType(type);
    c[i].SetAddr(output + group.start * out_width);
    Check(c[i].SetNdInfo({rows, out_width}));
    if (bias) {
      biases[i].SetType(type);
      biases[i].SetAddr(const_cast<T*>(bias + group.expert * out_width));
      Check(biases[i].SetNdInfo({out_width}));
    }
  }
  if (bias) {
    Check(gemm.RunWithBiasAdd(handle, c.data(), a.data(), b.data(),
                             biases.data(), groups.size()));
  } else {
    Check(gemm.Run(handle, c.data(), a.data(), b.data(), groups.size()));
  }
}

}  // namespace

size_t Operator<MoeFusedDense, Device::Type::kMoore>::workspace_size_in_bytes()
    const {
  const size_t rows = metadata_[6].numel();
  const size_t hidden = metadata_[1].size(1);
  const size_t intermediate = metadata_[3].size(2);
  const size_t element = metadata_[1].element_size();
  return Aligned(metadata_[5].numel() * sizeof(int32_t)) +
         2 * Aligned(rows * hidden * element) +
         Aligned(rows * 2 * intermediate * element) +
         Aligned(rows * intermediate * element);
}

void Operator<MoeFusedDense, Device::Type::kMoore>::operator()(
    Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
    const Tensor weights, const Tensor ids, const Tensor sorted,
    const Tensor experts, const Tensor total, size_t block_size,
    const std::optional<Tensor> bias1, const std::optional<Tensor> bias2) const {
  Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total,
             block_size, bias1, bias2);
  std::vector<Tensor> views{output, hidden, w13, w2, weights, ids, sorted, experts, total};
  if (bias1) views.push_back(*bias1);
  if (bias2) views.push_back(*bias2);
  moe_detail::Workspace(workspace_, workspace_size_in_bytes_,
                        workspace_size_in_bytes(), views);

  // GroupedMatMul takes host-side matrix descriptors of the aligned routes.
  const auto stream = static_cast<musaStream_t>(stream_);
  int32_t aligned_rows;
  std::vector<int32_t> block_experts(experts.numel());
  Check(musaMemcpyAsync(&aligned_rows, total.data(), sizeof(aligned_rows),
                        musaMemcpyDeviceToHost, stream));
  Check(musaMemcpyAsync(block_experts.data(), experts.data(),
                        block_experts.size() * sizeof(int32_t),
                        musaMemcpyDeviceToHost, stream));
  Check(musaStreamSynchronize(stream));
  moe_detail::Require(aligned_rows >= 0 && size_t(aligned_rows) <= sorted.numel() &&
                      size_t(aligned_rows) % block_size == 0 &&
                      size_t(aligned_rows) / block_size <= block_experts.size());

  std::vector<ExpertRows> groups;
  for (size_t row = 0; row < size_t(aligned_rows); row += block_size) {
    const auto expert = block_experts[row / block_size];
    moe_detail::Require(expert >= 0 && size_t(expert) < w13.size(0));
    if (!groups.empty() && groups.back().expert == size_t(expert)) {
      groups.back().count += block_size;
    } else {
      groups.push_back({size_t(expert), row, block_size});
    }
  }

  const size_t routes = ids.numel();
  const size_t topk = ids.size(1);
  const size_t width = hidden.size(1);
  const size_t mid = w2.size(2);
  auto* inverse = static_cast<int32_t*>(workspace_);
  Check(musaMemsetAsync(inverse, 0xff, routes * sizeof(int32_t), stream));

  DispatchFunc<ReducedFloatTypes>(
      hidden.dtype(),
      [&](auto tag) {
        using T = TypeMapType<kDevice, decltype(tag)::value>;
        auto* packed = reinterpret_cast<T*>(
            static_cast<char*>(workspace_) + Aligned(routes * sizeof(int32_t)));
        const auto rows = sorted.numel();
        auto* gate_up = packed + Aligned(rows * width * sizeof(T)) / sizeof(T);
        auto* activated = gate_up + Aligned(rows * 2 * mid * sizeof(T)) / sizeof(T);
        auto* result = activated + Aligned(rows * mid * sizeof(T)) / sizeof(T);

        if (!groups.empty()) {
          Pack<<<aligned_rows, kThreads, 0, stream>>>(
              static_cast<const T*>(hidden.data()),
              static_cast<const int32_t*>(sorted.data()), packed, inverse,
              routes, topk, width);
          dnn::Handle handle(hidden.device().index());
          Check(handle.SetStream(stream));
          dnn::GroupedMatMul gemm;
          Check(gemm.SetComputeMode(dnn::GroupedMatMul::ComputeMode::TENSOR));
          Check(gemm.SetTranspose(false, true));
          Check(gemm.SetAlpha(1));
          Check(gemm.SetBeta(0));
          Check(gemm.SetGamma(1));
          const auto type = hidden.dtype() == DataType::kBFloat16
                                ? dnn::Tensor::Type::BFLOAT16
                                : dnn::Tensor::Type::HALF;
          Project(handle, gemm, groups, packed, static_cast<const T*>(w13.data()),
                  bias1 ? static_cast<const T*>(bias1->data()) : nullptr,
                  gate_up, width, 2 * mid, type);
          const size_t activation_count = aligned_rows * mid;
          SiluAndMulKernel<kDevice, T, kThreads>
              <<<(activation_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                  activated, gate_up, nullptr, nullptr, nullptr, nullptr,
                  activation_count, 2, mid, true, true);
          Project(handle, gemm, groups, activated, static_cast<const T*>(w2.data()),
                  bias2 ? static_cast<const T*>(bias2->data()) : nullptr,
                  result, mid, width, type);
        }
        Combine<<<output.size(0), kThreads, 0, stream>>>(
            result, inverse, static_cast<const float*>(weights.data()),
            static_cast<T*>(output.data()), topk, width);
      },
      "Moore MoeFusedDense");
  Check(musaGetLastError());
}

}  // namespace infini::ops
