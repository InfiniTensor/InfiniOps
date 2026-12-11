// Register a standalone provider for InfiniTensor's existing AveragePool node.
#include "core/graph.h"
#include "core/kernel.h"
#include "core/runtime.h"
#include "operators/pooling.h"

#include <infini/ops/contracts/avg_pool2d.h>

#include <iostream>
#include <stdexcept>

namespace {
namespace ops = infini::ops;
using Contract = ops::contracts::AvgPool2d;
constexpr char provider_id[] = "builtin.cpu.avg_pool2d.f32";

class ExternalCpuRuntime final : public infini::NativeCpuRuntimeObj {
public:
  ExternalCpuRuntime() { provider = infini::ExecutionProvider::Infini; }
};

ops::Tensor view(const infini::Tensor &tensor) {
  if (!(tensor->getDType() == infini::DataType::Float32))
    throw std::invalid_argument("the pooling adapter requires FP32 storage");
  const auto shape = tensor->getDims();
  const auto strides = tensor->getStride();
  return {tensor->getRawDataPtr<void *>(),
          ops::Tensor::Shape(shape.begin(), shape.end()), ops::DataType::kFloat32,
          ops::Device(ops::Device::Type::kCpu, 0),
          ops::Tensor::Strides(strides.begin(), strides.end())};
}

class ExternalAvgPool2d final : public infini::CpuKernelWithoutConfig {
public:
  mutable int executions = 0;

  void compute(const infini::Operator &op, const infini::RuntimeObj *) const override {
    const auto pool = infini::as<infini::AvgPoolObj>(op);
    const auto [pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w] =
        pool->getPadStrideDilation();
    if (dilation_h != 1 || dilation_w != 1)
      throw std::invalid_argument("AvgPool2d uses undilated windows");
    const Contract::Args args{view(pool->getInputs(0)), view(pool->getOutput())};
    if (args.input.ndim() != 4)
      throw std::invalid_argument("the InfiniTensor pooling adapter requires NCHW");
    Contract::Attrs attrs;
    attrs.kernel = {pool->getKh(), pool->getKw()};
    attrs.stride = {stride_h, stride_w};
    attrs.padding = {pad_h, pad_w};
    attrs.ceil_mode = pool->getCeilMode() != 0;
    const ops::Context context(args.out.device());
    auto plan = ops::functional::prepare_avg_pool2d(context, args.input, args.out, attrs);
    if (plan.provider_id() != provider_id)
      throw std::runtime_error("the installed AvgPool2d provider was not selected");
    plan.run(context, args);
    ++executions;
  }
};

void run(const infini::Runtime &runtime) {
  auto graph = infini::make_ref<infini::GraphObj>(runtime);
  auto input = graph->addTensor({1, 1, 2, 3}, infini::DataType::Float32);
  auto output = graph->addOp<infini::AvgPoolObj>(
      input, nullptr, 2, 2, 1, 1, 1, 0, 1, 2, 0)->getOutput();
  if (output->getDims() != infini::Shape{1, 1, 3, 1})
    throw std::runtime_error("the fixed graph produced an unexpected pooling shape");
  graph->dataMalloc();
  for (const float factor : {1.0f, -2.0f}) {
    const std::vector<float> values{factor, 2 * factor, 7 * factor,
                                    3 * factor, 4 * factor, 8 * factor};
    const std::vector<float> expected{0.75f * factor, 2.5f * factor, 1.75f * factor};
    input->copyin(values);
    runtime->run(graph);
    if (output->copyout<float>() != expected || input->copyout<float>() != values)
      throw std::runtime_error("pooling outputs or read-only inputs differ");
  }
}

void reject_incompatible_geometry(const infini::Runtime &runtime, const infini::Shape &shape,
                                  int kernel, int stride, int ceil_mode, const char *reason) {
  auto graph = infini::make_ref<infini::GraphObj>(runtime);
  auto input = graph->addTensor(shape, infini::DataType::Float32);
  auto output = graph->addOp<infini::AvgPoolObj>(
      input, nullptr, kernel, 1, 1, 1, 1, 0, stride, 1, ceil_mode)->getOutput();
  graph->dataMalloc();
  input->copyin(std::vector<float>(input->size(), 1.0f));
  const std::vector<float> sentinel(output->size(), -99.0f);
  output->copyin(sentinel);
  try {
    runtime->run(graph);
  } catch (const std::invalid_argument &error) {
    if (std::string(error.what()).find(reason) == std::string::npos ||
        output->copyout<float>() != sentinel)
      throw;
    return;
  }
  throw std::runtime_error("unsupported pooling geometry reached execution");
}
} // namespace

int main() {
  auto *kernel = new ExternalAvgPool2d();
  auto &registry = infini::KernelRegistry::getInstance();
  registry.registerKernel(
      infini::KernelAttrs{infini::ExecutionProvider::Infini, infini::OpType::AveragePool},
      kernel, "ExternalInfiniOpsAvgPool2d");
  run(infini::NativeCpuRuntimeObj::getInstance());
  const auto external = infini::make_ref<ExternalCpuRuntime>();
  run(external);
  reject_incompatible_geometry(external, {1, 3, 1}, 3, 1, 0, "requires NCHW");
  reject_incompatible_geometry(external, {1, 1, 2, 2}, 2, 3, 1, "output shape differs");
  if (kernel->executions != 2)
    throw std::runtime_error("the installed provider must execute twice");
  std::cout << "INFINITENSOR_AVGPOOL2D_PASSED provider=" << provider_id
            << " executions=" << kernel->executions << " rejections=2\n";
}
