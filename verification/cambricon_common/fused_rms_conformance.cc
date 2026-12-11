#include "tensor_fixture.h"
#include <infini/ops/contracts/fused_add_rms_norm.h>

#include <iostream>
#include <memory>
#include <sstream>

namespace {
using namespace cambricon_test;
using infini::ops::Context;
using Contract = infini::ops::contracts::FusedAddRmsNorm;

template <class Word>
void run(std::istream &fixture, DataType dtype, bool legacy) {
  const Device device(Device::Type::kCambricon, 0);
  bool weighted;
  float epsilon;
  require(bool(fixture >> weighted >> epsilon), "missing fused RMS attributes");
  InputPair<Word> input(fixture, dtype, device), residual(fixture, dtype, device);
  std::unique_ptr<InputPair<Word>> weight;
  if (weighted)
    weight = std::make_unique<InputPair<Word>>(fixture, dtype, device);
  const std::optional<Tensor> w1 = weight ? std::optional<Tensor>(weight->a) : std::nullopt;
  const std::optional<Tensor> w2 = weight ? std::optional<Tensor>(weight->b) : std::nullopt;
  Queue first, second;
  {
#ifndef TEST_MODERN_ONLY
    if (legacy) {
      using infini::ops::FusedAddRmsNorm;
      using infini::ops::Handle;
      const auto config = FusedAddRmsNorm::DefaultConfig(device.type());
      require(config.implementation_index() == 0 &&
                  FusedAddRmsNorm::CanMake(config, input.a, residual.a, w1, epsilon),
              "legacy slot or support query changed");
      const auto plan = FusedAddRmsNorm::Make(config, input.a, residual.a, w1, epsilon);
      require(plan->workspace_size_in_bytes() == 0 && !plan->capture_safe(), "legacy plan metadata changed");
      Handle handle;
      handle.set_stream(first.value);
      FusedAddRmsNorm::Call(handle, config, input.a, residual.a, w1, epsilon);
      handle.set_stream(second.value);
      (*plan)(handle, input.b, residual.b, w2, epsilon);
    } else
#endif
    {
      require(!legacy, "legacy interface is absent from this SDK");
      Context context(device);
      context.stream = first.value;
      const Contract::Attrs attrs{epsilon};
      const auto &registry = infini::ops::sdk::global_registry();
      auto plan = registry.prepare<Contract>(context, {input.a, residual.a, w1}, attrs);
      require(plan.workspace_size_in_bytes() == 0 && !plan.capture_safe(), "modern plan metadata changed");
      infini::ops::functional::fused_add_rms_norm(context, input.a, residual.a, w1, attrs);
      context.stream = second.value;
      plan.call(context, {input.b, residual.b, w2});
    }
  }
  check(cnrtQueueSync(first.value));
  check(cnrtQueueSync(second.value));
  std::cout << "META 0 0\n";
  const auto print = [](const Buffer &buffer) {
    for (Word word : buffer.get<Word>())
      std::cout << ' ' << word;
  };
  for (bool rebound : {false, true}) {
    std::cout << "OUTPUT";
    print(rebound ? input.second : input.first);
    print(rebound ? residual.second : residual.first);
    if (weight)
      print(rebound ? weight->second : weight->first);
    std::cout << '\n';
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "usage: fused_rms MODE DTYPE FIXTURE");
    const std::string mode = argv[1];
    const std::string dtype = argv[2];
    require(mode == "modern" || mode == "legacy", "unknown execution mode");
    std::istringstream fixture(argv[3]);
    use_isolated_card();
    if (dtype == "f32")
      run<std::uint32_t>(fixture, DataType::kFloat32, mode == "legacy");
    else if (dtype == "f16" || dtype == "bf16")
      run<std::uint16_t>(fixture, dtype == "f16" ? DataType::kFloat16 : DataType::kBFloat16,
                         mode == "legacy");
    else
      throw std::runtime_error("unsupported fixture dtype");
    fixture >> std::ws;
    require(fixture.eof(), "unexpected trailing fixture data");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
