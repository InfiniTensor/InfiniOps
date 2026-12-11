#include "submission.h"

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/ops/topk_sigmoid/kernel.cuh"
#include "native/cuda/ops/topk_softmax/kernel.cuh"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace infini::ops::nvidia_moe_topk {
namespace {
constexpr auto device = Device::Type::kNvidia;

class DeviceGuard {
public:
  explicit DeviceGuard(int selected) {
    [[maybe_unused]] auto status = cudaGetDevice(&previous_);
    assert(status == cudaSuccess && "MoE top-k could not query its CUDA device");
    if (previous_ != selected) {
      status = cudaSetDevice(selected);
      assert(status == cudaSuccess && "MoE top-k could not select its CUDA device");
      restore_ = true;
    }
  }

  ~DeviceGuard() {
    if (restore_) {
      [[maybe_unused]] const auto status = cudaSetDevice(previous_);
      assert(status == cudaSuccess && "MoE top-k could not restore the previous CUDA device");
    }
  }

private:
  int previous_ = 0;
  bool restore_ = false;
};

template <bool Softmax>
[[noreturn]] void unsupported_dtype(DataType dtype) {
  std::fprintf(stderr, "dispatch error (void): value %d not supported in the context: "
                       "Operator<%s, Device::Type::kNvidia>::operator()\n",
               static_cast<int>(dtype), Softmax ? "TopkSoftmax" : "TopkSigmoid");
  std::abort();
}

template <bool Softmax, class Input, class Index>
void launch(cudaStream_t stream, const Geometry &g, const Bindings &b, float parameter, float min_sum) {
  constexpr unsigned threads = 256;
  auto *ids = static_cast<Index *>(b.indices);
  const auto *input = static_cast<const Input *>(b.input);
  if constexpr (Softmax) {
    topk_softmax_detail::TopkSoftmaxKernel<threads, device, Input, Index>
        <<<static_cast<unsigned>(g.tokens), threads, 0, stream>>>(
            input, b.bias, b.padding, b.weights, ids, b.token_indices,
            g.tokens, g.experts, g.topk, g.renormalize, parameter, min_sum);
  } else {
    topk_sigmoid_detail::TopkSigmoidKernel<threads, device, Input, Index>
        <<<static_cast<unsigned>(g.tokens), threads, 0, stream>>>(
            input, b.bias, b.padding, b.weights, ids, b.token_indices,
            g.tokens, g.experts, g.topk, g.renormalize, parameter);
  }
}

template <bool Softmax, class Input>
void launch_index_type(cudaStream_t stream, const Geometry &g, const Bindings &b,
                       float parameter, float min_sum) {
  switch (g.index_dtype) {
  case DataType::kInt32:
    return launch<Softmax, Input, std::int32_t>(stream, g, b, parameter, min_sum);
  case DataType::kUInt32:
    return launch<Softmax, Input, std::uint32_t>(stream, g, b, parameter, min_sum);
  case DataType::kInt64:
    return launch<Softmax, Input, std::int64_t>(stream, g, b, parameter, min_sum);
  default:
    unsupported_dtype<Softmax>(g.index_dtype);
  }
}

template <bool Softmax>
void submit(cudaStream_t stream, const Geometry &g, const Bindings &b, float parameter, float min_sum) {
  if (!g.tokens)
    return;
  DeviceGuard guard(g.device_index);
  switch (g.input_dtype) {
  case DataType::kFloat32:
    launch_index_type<Softmax, float>(stream, g, b, parameter, min_sum);
    break;
  case DataType::kFloat16:
    launch_index_type<Softmax, __half>(stream, g, b, parameter, min_sum);
    break;
  case DataType::kBFloat16:
    launch_index_type<Softmax, __nv_bfloat16>(stream, g, b, parameter, min_sum);
    break;
  default:
    unsupported_dtype<Softmax>(g.input_dtype);
  }
  [[maybe_unused]] const auto status = cudaGetLastError();
  assert(status == cudaSuccess && "MoE top-k CUDA kernel launch failed");
}
} // namespace

void submit_softmax(cudaStream_t stream, const Geometry &geometry, const Bindings &buffers,
                    float softcap, float min_sum) {
  submit<true>(stream, geometry, buffers, softcap, min_sum);
}

void submit_sigmoid(cudaStream_t stream, const Geometry &geometry, const Bindings &buffers,
                    float routed_scale) {
  submit<false>(stream, geometry, buffers, routed_scale, 0.F);
}
} // namespace infini::ops::nvidia_moe_topk
