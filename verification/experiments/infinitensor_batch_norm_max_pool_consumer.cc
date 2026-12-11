// Exercise the fixed InfiniTensor nodes with external CPU kernel registrations.
#include "core/graph.h"
#include "core/kernel.h"
#include "core/runtime.h"
#include "operators/batch_norm.h"
#include "operators/pooling.h"

#include <infini/ops/contracts/batch_norm_inference.h>
#include <infini/ops/contracts/max_pool2d.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
namespace ops = infini::ops;
using BatchNorm = ops::contracts::BatchNormInference;
using MaxPool = ops::contracts::MaxPool2d;

class ExternalCpuRuntime final : public infini::NativeCpuRuntimeObj {
public:
  ExternalCpuRuntime() { provider = infini::ExecutionProvider::Infini; }
};

ops::Tensor view(const infini::Tensor &tensor) {
  if (!(tensor->getDType() == infini::DataType::Float32))
    throw std::invalid_argument("the CPU adapter requires FP32 storage");
  const auto shape = tensor->getDims();
  const auto strides = tensor->getStride();
  return {tensor->getRawDataPtr<void *>(), ops::Tensor::Shape(shape.begin(), shape.end()),
          ops::DataType::kFloat32, ops::Device(ops::Device::Type::kCpu, 0),
          ops::Tensor::Strides(strides.begin(), strides.end())};
}

template <class Contract>
void run_provider(const typename Contract::Args &args, const typename Contract::Attrs &attrs,
                  const char *expected_provider) {
  const ops::Context ctx(args.out.device());
  auto plan = ops::sdk::global_registry().prepare<Contract>(ctx, args, attrs);
  if (plan.provider_id() != expected_provider)
    throw std::runtime_error("unexpected installed provider");
  plan.run(ctx, args);
}

class ExternalBatchNorm final : public infini::CpuKernelWithoutConfig {
public:
  mutable int executions = 0;

  void compute(const infini::Operator &op, const infini::RuntimeObj *) const override {
    const auto bn = infini::as<infini::BatchNormObj>(op);
    if (bn->getTrainingMode())
      throw std::invalid_argument("this BatchNorm adapter is for inference");
    BatchNorm::Attrs attrs;
    attrs.epsilon = bn->getEps();
    run_provider<BatchNorm>(
        {view(bn->getInputs(0)), view(bn->getInputs(1)), view(bn->getInputs(2)),
         view(bn->getOutput()), view(bn->getInputs(3)), view(bn->getInputs(4))},
        attrs, "builtin.cpu.batch_norm_inference.f32");
    ++executions;
  }
};

class ExternalMaxPool final : public infini::CpuKernelWithoutConfig {
public:
  mutable int executions = 0;

  void compute(const infini::Operator &op, const infini::RuntimeObj *) const override {
    const auto pool = infini::as<infini::MaxPoolObj>(op);
    const MaxPool::Args args{view(pool->getInputs(0)), view(pool->getOutput()), std::nullopt};
    if (args.input.ndim() != 4)
      throw std::invalid_argument("the InfiniTensor pooling adapter requires NCHW");
    const auto [ph, pw, sh, sw, dh, dw] = pool->getPadStrideDilation();
    MaxPool::Attrs attrs;
    attrs.kernel = {pool->getKh(), pool->getKw()};
    attrs.stride = {sh, sw};
    attrs.padding = {ph, pw};
    attrs.dilation = {dh, dw};
    attrs.ceil_mode = pool->getCeilMode() != 0;
    run_provider<MaxPool>(args, attrs, "builtin.cpu.max_pool2d.f32");
    ++executions;
  }
};

bool close_output(float actual, float expected) {
  return std::isfinite(actual) && std::isfinite(expected) &&
      std::abs(actual - expected) <= 1e-6F + 1e-6F * std::abs(expected);
}

void run(bool naive) {
  const auto runtime = infini::make_ref<ExternalCpuRuntime>();
  auto graph = infini::make_ref<infini::GraphObj>(runtime);
  auto x = graph->addTensor({1, 2, 4, 4}, infini::DataType::Float32);
  x->setInput();
  std::array<infini::Tensor, 4> params;
  for (auto &param : params) {
    param = graph->addTensor({2}, infini::DataType::Float32);
    param->setInput();
  }
  const auto bn = graph->addOp<infini::BatchNormObj>(
      x, nullptr, params[0], params[1], params[2], params[3]);
  const auto y = graph->addOp<infini::MaxPoolObj>(
      bn->getOutput(), nullptr, 2, 2, 1, 1, 0, 0, 2, 2, 0)->getOutput();
  y->setOutput();
  for (const int channels : {2, 3, 2}) {
    x->setShape({1, channels, 4, 4});
    for (const auto &param : params)
      param->setShape({channels});
    graph->shape_infer();
    graph->dataMalloc(naive);
    for (int step = 0; step < 3; ++step) {
      std::vector<float> input(channels * 16), expected;
      std::array<std::vector<float>, 4> data;
      for (auto &v : data)
        v.resize(channels);
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>((13 * i) % 37) - 20.0F + step;
      for (int c = 0; c < channels; ++c) {
        data[0][c] = static_cast<float>(c - step);
        data[1][c] = static_cast<float>(4 + c + step);
        data[2][c] = static_cast<float>((step % 2 ? -1 : 1) * (1 + c + step));
        data[3][c] = static_cast<float>(-1 + 2 * step - c);
        const double variance = data[1][c];
        const auto std_dev = std::sqrt(variance + bn->getEps());
        for (const int offset : {0, 2, 8, 10}) {
          auto maximum = -std::numeric_limits<float>::infinity();
          for (const int tap : {0, 1, 4, 5}) {
            const double value = input[c * 16 + offset + tap];
            const auto normalized = (value - data[0][c]) / std_dev;
            const auto affine = static_cast<float>(normalized * data[2][c] + data[3][c]);
            maximum = std::max(maximum, affine);
          }
          expected.push_back(maximum);
        }
      }
      x->copyin(input);
      for (std::size_t i = 0; i < params.size(); ++i)
        params[i]->copyin(data[i]);
      runtime->run(graph);
      const auto actual = y->copyout<float>();
      if (y->getDims() != infini::Shape{1, channels, 2, 2} ||
          !std::equal(actual.begin(), actual.end(), expected.begin(), expected.end(), close_output) ||
          x->copyout<float>() != input)
        throw std::runtime_error("dynamic BatchNorm and MaxPool output differs");
      for (std::size_t i = 0; i < params.size(); ++i) {
        if (params[i]->copyout<float>() != data[i])
          throw std::runtime_error("BatchNorm changed a bound parameter");
      }
    }
  }
}
} // namespace

int main() {
  if (close_output(std::numeric_limits<float>::quiet_NaN(), 1) ||
      close_output(std::numeric_limits<float>::infinity(), 1))
    throw std::runtime_error("the dynamic output comparison must reject nonfinite results");
  auto &registry = infini::KernelRegistry::getInstance();
  auto *bn = new ExternalBatchNorm();
  auto *pool = new ExternalMaxPool();
  registry.registerKernel({infini::ExecutionProvider::Infini, infini::OpType::BatchNormalization},
                          bn, "ExternalInfiniOpsBatchNormInference");
  registry.registerKernel({infini::ExecutionProvider::Infini, infini::OpType::MaxPool},
                          pool, "ExternalInfiniOpsMaxPool2d");
  run(false);
  run(true);
  if (bn->executions != 18 || pool->executions != 18)
    throw std::runtime_error("each installed provider must execute 18 times");
  std::cout << "INFINITENSOR_DYNAMIC_CPU_BATCH_NORM_MAX_POOL_PASSED executions=18\n";
}
