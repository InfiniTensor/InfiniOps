// Experimental adapters: this TU never links to a pre-existing InfiniOps DSO.
#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>
#include "cpu_adapter.h"
#include "native/cuda/nvidia/data_type_.h"
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "cuda_adapter.h"

namespace infini::ops {
// Borrowed only for the synchronous host execution expression. No adapter or
// prepared metadata stores Input. Constructors still take owning RT views.
class BorrowedTensor {
public:
  explicit BorrowedTensor(const Tensor &value) noexcept : value_(&value) {}
  BorrowedTensor(Tensor &&) = delete;
  void *data() { return const_cast<void *>(value_->data()); }
  const void *data() const { return value_->data(); }
  auto shape() const { return value_->shape(); }
  auto strides() const { return value_->strides(); }
  const auto &dtype() const { return value_->dtype(); }
  const auto &device() const { return value_->device(); }
  auto ndim() const { return value_->ndim(); }
  auto size(Tensor::Index i) const { return value_->size(i); }
  auto stride(Tensor::Index i) const { return value_->stride(i); }
  auto numel() const { return value_->numel(); }
private:
  const Tensor *value_;
};
static_assert(std::is_trivially_copyable_v<BorrowedTensor>);
static_assert(sizeof(BorrowedTensor) == sizeof(const Tensor *));
#if EXPERIMENT_BORROWED
using ExecutionInput = BorrowedTensor;
#else
using ExecutionInput = Tensor;
#endif
using ExperimentCpu = CpuAdapter<ExecutionInput>;
class ExperimentCuda final
    : public CudaAdapter<Runtime<Device::Type::kNvidia>, ExecutionInput> {
public:
  using CudaAdapter<Runtime<Device::Type::kNvidia>, ExecutionInput>::CudaAdapter;
  bool capture_safe() const override { return true; }
};
} // namespace infini::ops

namespace infini::ops::compat {
// Only the full native Add signature gets the private execution ABI. The short
// overload retains formal Key dispatch, including Add's original alpha=1 rule.
template <>
void execute_native<Add, ExperimentCpu, AddOverload0, true>(
    const ExperimentCpu &kernel, const AddOverload0::Args &args) {
  kernel.run(ExecutionInput(std::get<0>(args)), ExecutionInput(std::get<1>(args)),
             std::get<2>(args), ExecutionInput(std::get<3>(args)));
}
template <>
void execute_native<Add, ExperimentCuda, AddOverload0, true>(
    const ExperimentCuda &kernel, const AddOverload0::Args &args) {
  kernel.run(ExecutionInput(std::get<0>(args)), ExecutionInput(std::get<1>(args)),
             std::get<2>(args), ExecutionInput(std::get<3>(args)));
}
} // namespace infini::ops::compat

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &) {}
INFINIOPS_INTERNAL void apply_assembled_defaults(Registry &) {}
INFINIOPS_INTERNAL void register_lm_native_providers(Registry &registry) {
  compat::Binding<Add>::add<ExperimentCpu>(
      registry, "lm.native.cpu.add.0", Device::Type::kCpu, 0,
      compat::legacy_interface_only);
  compat::Binding<Add>::add<ExperimentCuda>(
      registry, "lm.native.nvidia.add.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace infini::ops::sdk
