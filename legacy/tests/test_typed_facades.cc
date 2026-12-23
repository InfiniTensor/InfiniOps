#include <infini/ops.h>
#include <stdexcept>
#include <cmath>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <base/fused_qk_norm.h>
#include <base/matmul_weight_nz.h>
#include <capture_handle.h>
#include <tuning.h>
#else
#include <base/max_pool2d.h>
#include <base/onnx_gather.h>
#endif

using namespace infini::ops;
static void require(bool valid) {
  if (!valid) throw std::logic_error("legacy facade regression");
}
int main() {
  const auto cpu = Device::Type::kCpu;
  const Device device{cpu};
  float data[]{1, 2, 3, 4, 5, 6}, output[]{0, 0, 0, 0};
  Tensor input(data, {2,3}, DataType::kFloat32, device);
  Tensor out(output, {2,2}, DataType::kFloat32, device);
#if INFINIOPS_ENABLE_LM_COMPAT
  static_assert(Cast::kAutomaticDefault);
#ifdef TEST_EXTENDED_CPU
  const auto cfg = Matmul::DefaultConfig(cpu);
  float rhs[]{1,0, 0,1, 2,3};
  Tensor y(rhs, {3,2}, DataType::kFloat32, device);
  require(!Matmul::CanMake(cfg, input, input, out));
  Tensor alias(data, {2,2}, DataType::kFloat32, device);
  require(!Matmul::CanMake(cfg, input, y, alias));
  Matmul::Call(Handle{}, cfg, input, y, out);
  require(output[0]==7 && output[1]==11 && output[2]==16 && output[3]==23);
  Tensor vec(data, {3}, DataType::kFloat32, device);
  Tensor dot(output, {}, DataType::kFloat32, device);
  Matmul::Call(Handle{}, cfg, vec, vec, dot);
  require(output[0]==14);
  const auto residual_cfg = FusedAddRmsNorm::DefaultConfig(cpu);
  float skip[]{2,2,-3, -1,-1,-6};
  Tensor residual(skip, {2,3}, DataType::kFloat32, device);
  require(!FusedAddRmsNorm::CanMake(residual_cfg, input, input, std::nullopt, 0.f));
  auto fused = FusedAddRmsNorm::Make(residual_cfg, input, residual, std::nullopt, 0.f);
  (*fused)(Handle{}, input, residual, std::nullopt, 0.f);
  for (int i = 0; i < 6; ++i) {
    const float value = i % 3 == 2 ? 0.f : float(i % 3 + 3);
    require(skip[i] == value && std::abs(data[i] - value / std::sqrt(25.f / 3)) < 1e-6f);
  }
#endif
  require(!RmsNorm::Valid(input, input, out));
  {
    const auto config = RmsNorm::DefaultConfig(cpu);
    float x[120]{}, w[5]{}, result[120]{};
    Tensor weight(w, {5}, DataType::kFloat32, device);
    for (const auto &shape : {Tensor::Shape{5}, Tensor::Shape{4,5},
                              Tensor::Shape{3,4,5}, Tensor::Shape{2,3,4,5}}) {
      Tensor src(x, shape, DataType::kFloat32, device);
      Tensor dst(result, shape, DataType::kFloat32, device);
      const bool supported = shape.size() == 2 || shape.size() == 3;
      require(RmsNorm::Valid(src, weight, dst));
      require(RmsNorm::supports(src, weight, dst) == supported);
      require(RmsNorm::supports(src, weight, .5f, dst) == supported);
      require(RmsNorm::CanMake(config, src, weight, dst) == supported);
      require(RmsNorm::CanMake(config, src, weight, .5f, dst) == supported);
    }
  }
  require(MatmulWeightNz::active_implementation_indices(cpu).empty());
  require(!MatmulWeightNz::CanMake(Config{}, input, input, out));
  auto updates = std::make_shared<CaptureHandle::Updates>();
  auto handle = CaptureHandle(updates).Clone();
  int calls = 0;
  dynamic_cast<CaptureHandle &>(*handle).BeforeReplay([&] { ++calls; });
  require(calls == 0);
  for (auto &fn : *updates) fn();
  require(calls == 1);
  updates.reset();
  try {
    dynamic_cast<CaptureHandle &>(*handle).BeforeReplay([] {});
    return 2;
  } catch (const std::logic_error &) {}
  TuningManager::Instance().InitializeFromEnvironment();
#else
  int64_t ids[]{2,-3};
  Tensor indices(ids, {2}, DataType::kInt64, device);
  auto cfg = OnnxGather::DefaultConfig(cpu);
  require(OnnxGather::CanMake(cfg, input, indices, -1, out));
  require(!OnnxGather::CanMake(cfg, input, indices, 2, out));
  auto plan = OnnxGather::Make(cfg, input, indices, -1, out);
  (*plan)(Handle{}, input, indices, -1, out);
  require(output[0] == 3 && output[1] == 1 && output[2] == 6 && output[3] == 4);
  ids[0] = 1;
  OnnxGather::Call(Handle{}, cfg, input, indices, -1, out);
  require(output[0] == 2 && output[2] == 5);
  cfg.set_implementation_index(0);
  OnnxGather::Call(Handle{}, cfg, input, indices, -1, out);
  require(OnnxGather::CanMake(Config::Automatic(), input, indices, -1, out));
  OnnxGather::Call(Handle{}, Config::Automatic(), input, indices, -1, out);
  struct Mandatory final : Config {
    bool requires_config_aware_provider() const override { return true; }
  } unsupported;
  unsupported.set_implementation_index(0);
  require(!OnnxGather::CanMake(unsupported, input, indices, -1, out));
  try {
    OnnxGather::Call(Handle{}, unsupported, input, indices, -1, out);
    return 4;
  } catch (const std::invalid_argument &) {}
  try {
    OnnxGather::Make(unsupported, input, indices, -1, out);
    return 5;
  } catch (const std::invalid_argument &) {}
  OnnxGather::clear_cache();
  OnnxGather::Call(Handle{}, cfg, input, indices, -1, out);
  cfg.set_implementation_index(1);
  require(!OnnxGather::CanMake(cfg, input, indices, -1, out));
  ids[0] = 0;
  ids[1] = 3;
  try {
    (*plan)(input, indices, -1, out);
    return 3;
  } catch (const std::out_of_range &) {}
  require(output[0] == 2);
  Tensor image(data, {1,2,3}, DataType::kFloat32, device);
  Tensor pooled(output, {1,1,2}, DataType::kFloat32, device);
  using V = std::vector<int64_t>;
  MaxPool2d::Call(Handle{}, MaxPool2d::DefaultConfig(cpu), image, V{2,2}, V{1,1},
                  V{0,0}, V{1,1}, false, pooled);
  require(output[0] == 5 && output[1] == 6);
#endif
}
