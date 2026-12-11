#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/torch_npu/stock_aten/submission.h"
#include "../../../providers/ascend/torch_npu/stock_aten/binary.h"
#include "../../../providers/ascend/torch_npu/stock_aten/tensor_ops.h"
#include "aten_activations.h"
#include "aten_binary.h"
#include "aten_tensor_ops.h"

namespace infini::ops {
namespace {
namespace npu = ascend::torch_npu;

class AscendRelu final : public Relu {
public:
  using Relu::Relu;

  void operator()(Tensor input, Tensor out) const override {
    npu::submit_relu(execution_context(out.device()), input, out);
  }
};

class AscendNativeBatchNorm final : public NativeBatchNorm {
public:
  using NativeBatchNorm::NativeBatchNorm;

  void operator()(Tensor input, std::optional<Tensor> weight, std::optional<Tensor> bias,
                  std::optional<Tensor> running_mean, std::optional<Tensor> running_var,
                  bool training, double momentum, double eps, Tensor out,
                  Tensor save_mean, Tensor save_invstd) const override {
    npu::submit_native_batch_norm(execution_context(out.device()), input, weight, bias,
                                  running_mean, running_var, training, momentum, eps, out,
                                  save_mean, save_invstd);
  }
};

class AscendPermuteCopy final : public PermuteCopy {
public:
  using PermuteCopy::PermuteCopy;

  void operator()(Tensor input, std::vector<std::int64_t> dims, Tensor out) const override {
    npu::submit_permute_copy(execution_context(out.device()), input, dims, out);
  }
};

class AscendExpandCopy final : public ExpandCopy {
public:
  using ExpandCopy::ExpandCopy;

  void operator()(Tensor input, std::vector<std::int64_t> size, bool implicit, Tensor out) const override {
    npu::submit_expand_copy(execution_context(out.device()), input, size, implicit, out);
  }
};

class AscendMaxPool2dWithIndices final : public MaxPool2dWithIndices {
public:
  using MaxPool2dWithIndices::MaxPool2dWithIndices;

  void operator()(Tensor input, std::vector<std::int64_t> kernel, std::vector<std::int64_t> stride,
                  std::vector<std::int64_t> padding, std::vector<std::int64_t> dilation,
                  bool ceil_mode, Tensor out, Tensor indices) const override {
    npu::submit_max_pool2d_with_indices(
        execution_context(out.device()), input, kernel, stride, padding, dilation, ceil_mode, out, indices);
  }
};

template <class Op, class Implementation>
void register_slot(sdk::Registry &registry, const char *id) {
  using Binding = compat::Binding<Op>;
  Binding::template add<Implementation>(registry, id, Device::Type::kAscend,
                                        Binding::fixed_ascend_slot, compat::legacy_interface_only);
}
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_ascend_aten(Registry &registry) {
  constexpr auto device = Device::Type::kAscend;
  compat::Binding<Add>::add<compat::LegacyAtenAdd<npu::submit_add>>(
      registry, "ascend.torch_npu.add", device, 1, compat::legacy_interface_only);
  compat::Binding<Cat>::add<compat::LegacyAtenCat<npu::submit_cat>>(
      registry, "ascend.torch_npu.cat", device, 8, compat::legacy_interface_only);
  compat::Binding<Matmul>::add<compat::LegacyAtenBinary<Matmul, npu::submit_matmul>>(
      registry, "ascend.torch_npu.matmul", device, 8, compat::legacy_interface_only);
  compat::Binding<Mul>::add<compat::LegacyAtenBinary<Mul, npu::submit_mul>>(
      registry, "ascend.torch_npu.mul", device, 8, compat::legacy_interface_only);
  register_slot<AvgPool2d, compat::LegacyAtenAvgPool2d<npu::TensorOps>>(
      registry, "ascend.torch_npu.avg_pool2d");
  register_slot<Clip, compat::LegacyAtenClip<npu::TensorOps>>(
      registry, "ascend.torch_npu.clip");
  register_slot<Convolution, compat::LegacyAtenConvolution<npu::TensorOps>>(
      registry, "ascend.torch_npu.convolution");
  register_slot<Mean, compat::LegacyAtenMean<npu::TensorOps>>(
      registry, "ascend.torch_npu.mean");
  register_slot<SliceCopy, compat::LegacyAtenSliceCopy<npu::TensorOps>>(
      registry, "ascend.torch_npu.slice_copy");
  register_slot<Softmax, compat::LegacyAtenSoftmax<npu::TensorOps>>(
      registry, "ascend.torch_npu.softmax");
  register_slot<Gelu, compat::LegacyAtenGelu<npu::submit_gelu>>(
      registry, "ascend.torch_npu.gelu");
  register_slot<Hardsigmoid, compat::LegacyAtenUnary<Hardsigmoid, npu::submit_hardsigmoid>>(
      registry, "ascend.torch_npu.hardsigmoid");
  register_slot<Sigmoid, compat::LegacyAtenUnary<Sigmoid, npu::submit_sigmoid>>(
      registry, "ascend.torch_npu.sigmoid");
  register_slot<Silu, compat::LegacyAtenUnary<Silu, npu::submit_silu>>(
      registry, "ascend.torch_npu.silu");
  register_slot<Relu, AscendRelu>(registry, "ascend.torch_npu.relu");
  register_slot<NativeBatchNorm, AscendNativeBatchNorm>(registry, "ascend.torch_npu.native_batch_norm");
  register_slot<PermuteCopy, AscendPermuteCopy>(registry, "ascend.torch_npu.permute_copy");
  register_slot<ExpandCopy, AscendExpandCopy>(registry, "ascend.torch_npu.expand_copy");
  register_slot<MaxPool2dWithIndices, AscendMaxPool2dWithIndices>(
      registry, "ascend.torch_npu.max_pool2d_with_indices");
}
} // namespace sdk
} // namespace infini::ops
