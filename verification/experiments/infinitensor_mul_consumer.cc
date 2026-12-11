// External test adapter for InfiniTensor's existing Mul graph node.
#include "core/graph.h"
#include "core/kernel.h"
#include "core/runtime.h"
#include "operators/element_wise.h"

#include <infini/ops/contracts/mul.h>
#include <iostream>
#include <stdexcept>

namespace {
namespace ops = infini::ops;

class ExternalCpuRuntime final : public infini::NativeCpuRuntimeObj {
public:
  ExternalCpuRuntime() { provider = infini::ExecutionProvider::Infini; }
};

ops::Tensor view(const infini::Tensor &tensor) {
  if (!(tensor->getDType() == infini::DataType::Float32))
    throw std::invalid_argument("the sample adapter requires float32");
  const auto dimensions = tensor->getDims();
  const auto strides = tensor->getStride();
  return ops::Tensor(tensor->getRawDataPtr<void *>(),
                     ops::Tensor::Shape(dimensions.begin(), dimensions.end()),
                     ops::DataType::kFloat32,
                     ops::Device(ops::Device::Type::kCpu, 0),
                     ops::Tensor::Strides(strides.begin(), strides.end()));
}

class ExternalMul final : public infini::CpuKernelWithoutConfig {
public:
  mutable int executions = 0;

  void compute(const infini::Operator &op,
               const infini::RuntimeObj *) const override {
    const auto a = view(op->getInputs(0));
    const auto b = view(op->getInputs(1));
    const auto out = view(op->getOutput());
    ops::Context context(out.device());
    auto plan = ops::functional::prepare_mul(
        context, a, b, out, {}, ops::Policy{"example.cpu.mul"});
    if (plan.provider_id() != "example.cpu.mul")
      throw std::runtime_error("external Mul provider was not selected");
    plan.run(context, {a, b, out});
    ++executions;
  }
};

void run(const infini::Runtime &runtime, const std::vector<float> &left,
         const std::vector<float> &expected) {
  auto graph = infini::make_ref<infini::GraphObj>(runtime);
  auto a = graph->addTensor({2, 2}, infini::DataType::Float32);
  auto b = graph->addTensor({2}, infini::DataType::Float32);
  auto out = graph->addOp<infini::MulObj>(a, b, nullptr)->getOutput();
  graph->dataMalloc();
  const std::vector<float> right{10, -20};
  a->copyin(left);
  b->copyin(right);
  runtime->run(graph);
  if (out->copyout<float>() != expected || a->copyout<float>() != left ||
      b->copyout<float>() != right)
    throw std::runtime_error("Mul output or input immutability differs");
}
} // namespace

int main() {
  auto &registry = infini::KernelRegistry::getInstance();
  auto *kernel = new ExternalMul();
  registry.registerKernel(
      infini::KernelAttrs{infini::ExecutionProvider::Infini, infini::OpType::Mul},
      kernel, "ExternalInfiniOpsMul");
  auto native = infini::NativeCpuRuntimeObj::getInstance();
  auto external = infini::make_ref<ExternalCpuRuntime>();
  for (auto runtime : {infini::Runtime(native), infini::Runtime(external)}) {
    run(runtime, {1, -2, 3, 4}, {10, 40, 30, -80});
    run(runtime, {-4, 0, -2, -5}, {-40, 0, -20, 100});
  }
  if (kernel->executions != 2)
    throw std::runtime_error("external provider invocation count differs");
  std::cout << "PASS native and external Mul: two cases each, provider "
               "example.cpu.mul ran twice\n";
}
