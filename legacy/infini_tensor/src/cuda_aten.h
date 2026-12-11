#pragma once

#include <infini/ops/compat/generated.h>

#include "../../../providers/common/aten/cuda_style/submission.h"

namespace infini::ops::compat {
class CudaAtenAdd final : public Add {
public:
  CudaAtenAdd(Tensor input, Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out), device_index_(out.device().index()) {}

  CudaAtenAdd(Tensor input, Tensor other, Tensor out)
      : CudaAtenAdd(input, other, 1.0, out) {}

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    // The legacy slot uses the prepared layout and the current Torch stream.
    aten::cuda_style::submit_add(device_index_,
        {input.data(), input_shape_, input_strides_, input_type_},
        {other.data(), other_shape_, other_strides_, other_type_}, alpha,
        {out.data(), out_shape_, out_strides_, out_type_});
  }

private:
  int device_index_;
};

class CudaAtenMul final : public Mul {
public:
  using Mul::Mul;

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    aten::cuda_style::submit_mul(execution_context(out.device()), input, other, out);
  }
};

class CudaAtenRelu final : public Relu {
public:
  using Relu::Relu;

  void operator()(Tensor input, Tensor out) const override {
    aten::cuda_style::submit_relu(execution_context(out.device()), input, out);
  }
};

class CudaAtenGelu final : public Gelu {
public:
  using Gelu::Gelu;

  void operator()(Tensor input, std::string approximate, Tensor out) const override {
    aten::cuda_style::submit_gelu(execution_context(out.device()), input, approximate, out);
  }
};

class CudaAtenSigmoid final : public Sigmoid {
public:
  using Sigmoid::Sigmoid;

  void operator()(Tensor input, Tensor out) const override {
    aten::cuda_style::submit_sigmoid(execution_context(out.device()), input, out);
  }
};

class CudaAtenSilu final : public Silu {
public:
  using Silu::Silu;

  void operator()(Tensor input, Tensor out) const override {
    aten::cuda_style::submit_silu(execution_context(out.device()), input, out);
  }
};

class CudaAtenSoftmax final : public Softmax {
public:
  using Softmax::Softmax;

  void operator()(Tensor input, std::int64_t dim, std::optional<DataType> dtype,
                  Tensor out) const override {
    aten::cuda_style::submit_softmax(execution_context(out.device()), input, dim, dtype, out);
  }
};

class CudaAtenConvolution final : public Convolution {
public:
  using Convolution::Convolution;

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                  std::vector<std::int64_t> dilation, bool transposed,
                  std::vector<std::int64_t> output_padding, std::int64_t groups,
                  Tensor out) const override {
    aten::cuda_style::submit_convolution(execution_context(out.device()), input, weight, bias,
                                        stride, padding, dilation, transposed, output_padding,
                                        groups, out);
  }
};

class CudaAtenNativeBatchNorm final : public NativeBatchNorm {
public:
  using NativeBatchNorm::NativeBatchNorm;

  void operator()(Tensor input, std::optional<Tensor> weight, std::optional<Tensor> bias,
                  std::optional<Tensor> running_mean, std::optional<Tensor> running_var,
                  bool training, double momentum, double eps, Tensor out,
                  Tensor save_mean, Tensor save_invstd) const override {
    aten::cuda_style::submit_native_batch_norm(
        execution_context(out.device()), input, weight, bias, running_mean, running_var,
        training, momentum, eps, out, save_mean, save_invstd);
  }
};

class CudaAtenMaxPool2dWithIndices final : public MaxPool2dWithIndices {
public:
  using MaxPool2dWithIndices::MaxPool2dWithIndices;

  void operator()(Tensor input, std::vector<std::int64_t> kernel, std::vector<std::int64_t> stride,
                  std::vector<std::int64_t> padding, std::vector<std::int64_t> dilation,
                  bool ceil_mode, Tensor out, Tensor indices) const override {
    aten::cuda_style::submit_max_pool2d_with_indices(
        execution_context(out.device()), input, kernel, stride, padding, dilation, ceil_mode, out, indices);
  }
};
class CudaAtenAvgPool2d final : public AvgPool2d {
public:
  using AvgPool2d::AvgPool2d;

  void operator()(Tensor input, std::vector<std::int64_t> kernel,
                  std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                  bool ceil_mode, bool count_include_pad,
                  std::optional<std::int64_t> divisor, Tensor out) const override {
    aten::cuda_style::submit_avg_pool2d(execution_context(out.device()), input, kernel, stride, padding,
                                 ceil_mode, count_include_pad, divisor, out);
  }
};
class CudaAtenCat final : public Cat {
public:
  using Cat::Cat;

  void operator()(std::vector<Tensor> tensors, int64_t dim, Tensor out) const override {
    aten::cuda_style::submit_cat(execution_context(out.device()), tensors, dim, out);
  }
};
class CudaAtenClip final : public Clip {
public:
  using Clip::Clip;

  void operator()(Tensor input, std::optional<double> min, std::optional<double> max,
                  Tensor out) const override {
    aten::cuda_style::submit_clip(execution_context(out.device()), input, min, max, out);
  }

  void operator()(Tensor input, std::optional<Tensor> min, std::optional<Tensor> max,
                  Tensor out) const override {
    aten::cuda_style::submit_clip(execution_context(out.device()), input, min, max, out);
  }
};
class CudaAtenExpandCopy final : public ExpandCopy {
public:
  using ExpandCopy::ExpandCopy;

  void operator()(Tensor input, std::vector<int64_t> size, bool implicit, Tensor out) const override {
    aten::cuda_style::submit_expand_copy(execution_context(out.device()), input, size, implicit, out);
  }
};
class CudaAtenHardsigmoid final : public Hardsigmoid {
public:
  using Hardsigmoid::Hardsigmoid;

  void operator()(Tensor input, Tensor out) const override {
    aten::cuda_style::submit_hardsigmoid(execution_context(out.device()), input, out);
  }
};
class CudaAtenMatmul final : public Matmul {
public:
  using Matmul::Matmul;

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    aten::cuda_style::submit_matmul(execution_context(out.device()), input, other, out);
  }
};
class CudaAtenMean final : public Mean {
public:
  using Mean::Mean;

  void operator()(Tensor input, std::optional<std::vector<int64_t>> dim, bool keepdim,
                  std::optional<DataType> dtype, Tensor out) const override {
    aten::cuda_style::submit_mean(execution_context(out.device()), input, dim, keepdim, dtype, out);
  }

  void operator()(Tensor input, std::optional<DataType> dtype, Tensor out) const override {
    aten::cuda_style::submit_mean(execution_context(out.device()), input, dtype, out);
  }
};
class CudaAtenPermuteCopy final : public PermuteCopy {
public:
  using PermuteCopy::PermuteCopy;

  void operator()(Tensor input, std::vector<int64_t> dims, Tensor out) const override {
    aten::cuda_style::submit_permute_copy(execution_context(out.device()), input, dims, out);
  }
};
class CudaAtenSliceCopy final : public SliceCopy {
public:
  using SliceCopy::SliceCopy;

  void operator()(Tensor input, int64_t dim, std::optional<int64_t> start,
                  std::optional<int64_t> end, int64_t step, Tensor out) const override {
    aten::cuda_style::submit_slice_copy(execution_context(out.device()), input, dim, start, end, step, out);
  }
};

template <class Slots>
void register_cuda_aten(sdk::Registry &registry, Device::Type device, const std::string &prefix) {
#define INFINIOPS_CUDA_ATEN_BINDING(name, Op, Adapter, slot)                 \
  Binding<Op>::add<Adapter>(registry, prefix + "." #name, device, slot,      \
                           legacy_interface_only);
#include "cuda_aten_bindings.inc"
#undef INFINIOPS_CUDA_ATEN_BINDING
}

template <class Prefix, std::size_t Size>
constexpr auto cuda_aten_identifier(const char (&suffix)[Size]) {
  constexpr std::string_view prefix = Prefix::value;
  std::array<char, prefix.size() + Size - 1> result{};
  std::size_t offset = 0;
  for (const auto character : prefix)
    result[offset++] = character;
  for (std::size_t i = 0; i < Size - 1; ++i)
    result[offset++] = suffix[i];
  return result;
}

template <class Slots, class Prefix, Device::Type DeviceType>
struct FixedCudaAtenRoutes {
#define INFINIOPS_CUDA_ATEN_BINDING(name, Op, Adapter, slot)                 \
  struct Id_##name {                                                       \
    inline static constexpr auto bytes = cuda_aten_identifier<Prefix>("." #name); \
    inline static constexpr std::string_view value{bytes.data(), bytes.size()};  \
  };
#include "cuda_aten_bindings.inc"
#undef INFINIOPS_CUDA_ATEN_BINDING

  static constexpr auto entries() {
    return std::tuple_cat(std::tuple<>{}
#define INFINIOPS_CUDA_ATEN_BINDING(name, Op, Adapter, slot)                 \
    , Binding<Op>::template fixed_pinned_routes<Adapter, Id_##name, DeviceType, slot>()
#include "cuda_aten_bindings.inc"
#undef INFINIOPS_CUDA_ATEN_BINDING
    );
  }
};
} // namespace infini::ops::compat
