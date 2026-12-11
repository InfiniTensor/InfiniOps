#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/torch_mlu/activations/submission.h"
#include "../../../providers/cambricon/torch_mlu/binary/submission.h"
#include "../../../providers/cambricon/torch_mlu/max_pool2d_with_indices/submission.h"
#include "../../../providers/cambricon/torch_mlu/native_batch_norm/submission.h"
#include "../../../providers/cambricon/torch_mlu/tensor_ops/submission.h"
#include "aten_activations.h"
#include "aten_binary.h"
#include "aten_tensor_ops.h"

namespace infini::ops {
namespace {
namespace mlu = cambricon::torch_mlu;

template <class Op, class Implementation>
void register_slot(sdk::Registry &registry, const char *id) {
  using Binding = compat::Binding<Op>;
  Binding::template add<Implementation>(registry, id, Device::Type::kCambricon,
                                        Binding::fixed_cambricon_slot,
                                        compat::legacy_interface_only);
}

class CambriconNativeBatchNorm final : public NativeBatchNorm {
public:
  using NativeBatchNorm::NativeBatchNorm;

  void operator()(Tensor input, std::optional<Tensor> weight, std::optional<Tensor> bias,
                  std::optional<Tensor> running_mean, std::optional<Tensor> running_var,
                  bool training, double momentum, double eps, Tensor out,
                  Tensor save_mean, Tensor save_invstd) const override {
    cambricon::torch_mlu::submit_native_batch_norm(
        execution_context(out.device()), input, weight, bias, running_mean, running_var,
        training, momentum, eps, out, save_mean, save_invstd);
  }
};

class CambriconMaxPool2dWithIndices final : public MaxPool2dWithIndices {
public:
  using MaxPool2dWithIndices::MaxPool2dWithIndices;

  void operator()(Tensor input, std::vector<std::int64_t> kernel, std::vector<std::int64_t> stride,
                  std::vector<std::int64_t> padding, std::vector<std::int64_t> dilation,
                  bool ceil_mode, Tensor out, Tensor indices) const override {
    cambricon::torch_mlu::submit_max_pool2d_with_indices(
        execution_context(out.device()), input, kernel, stride, padding, dilation, ceil_mode, out, indices);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_cambricon_aten(Registry &registry) {
  register_slot<AvgPool2d, compat::LegacyAtenAvgPool2d<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.avg_pool2d");
  register_slot<Clip, compat::LegacyAtenClip<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.clip");
  register_slot<Convolution, compat::LegacyAtenConvolution<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.convolution");
  register_slot<ExpandCopy, compat::LegacyAtenExpandCopy<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.expand_copy");
  register_slot<Mean, compat::LegacyAtenMean<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.mean");
  register_slot<PermuteCopy, compat::LegacyAtenPermuteCopy<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.permute_copy");
  register_slot<SliceCopy, compat::LegacyAtenSliceCopy<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.slice_copy");
  register_slot<Softmax, compat::LegacyAtenSoftmax<mlu::TensorOps>>(
      registry, "cambricon.torch_mlu.softmax");
  compat::Binding<Add>::add<compat::LegacyAtenAdd<mlu::submit_add>>(
      registry, "cambricon.torch_mlu.add", Device::Type::kCambricon, 1,
      compat::legacy_interface_only);
  register_slot<Cat, compat::LegacyAtenCat<mlu::submit_cat>>(
      registry, "cambricon.torch_mlu.cat");
  register_slot<Matmul, compat::LegacyAtenBinary<Matmul, mlu::submit_matmul>>(
      registry, "cambricon.torch_mlu.matmul");
  register_slot<Mul, compat::LegacyAtenBinary<Mul, mlu::submit_mul>>(
      registry, "cambricon.torch_mlu.mul");
  register_slot<Gelu, compat::LegacyAtenGelu<mlu::submit_gelu>>(
      registry, "cambricon.torch_mlu.gelu");
  register_slot<Relu, compat::LegacyAtenUnary<Relu, mlu::submit_relu>>(
      registry, "cambricon.torch_mlu.relu");
  register_slot<Hardsigmoid, compat::LegacyAtenUnary<Hardsigmoid, mlu::submit_hardsigmoid>>(
      registry, "cambricon.torch_mlu.hardsigmoid");
  register_slot<Sigmoid, compat::LegacyAtenUnary<Sigmoid, mlu::submit_sigmoid>>(
      registry, "cambricon.torch_mlu.sigmoid");
  register_slot<Silu, compat::LegacyAtenUnary<Silu, mlu::submit_silu>>(
      registry, "cambricon.torch_mlu.silu");
  using BatchNorm = compat::Binding<NativeBatchNorm>;
  using MaxPool = compat::Binding<MaxPool2dWithIndices>;
  BatchNorm::add<CambriconNativeBatchNorm>(registry, "cambricon.torch_mlu.native_batch_norm",
      Device::Type::kCambricon, BatchNorm::fixed_cambricon_slot, compat::legacy_interface_only);
  MaxPool::add<CambriconMaxPool2dWithIndices>(registry, "cambricon.torch_mlu.max_pool2d_with_indices",
      Device::Type::kCambricon, MaxPool::fixed_cambricon_slot, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
