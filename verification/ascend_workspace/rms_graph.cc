#include <infini/ops.h>
#include "acl/acl.h"
#include "../ascend_common/device_fixture.h"

#include <cmath>
#include <iostream>
#include <utility>

using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;

struct Rms {
  static constexpr std::size_t width = 64;
  static constexpr float eps = .25f;
  Rms(const Stream &stream, Device device, std::size_t rows)
      : input(stream.value, std::vector<float>(rows * width, 2.f)),
        weight(stream.value, std::vector<float>(width, 1.f)),
        output(stream.value, std::vector<float>(rows * width, 0.f)),
        x(input.view(device, {rows, width}, DataType::kFloat32)),
        w(weight.view(device, {width}, DataType::kFloat32)),
        y(output.view(device, {rows, width}, DataType::kFloat32)) {
    Config config;
    config.set_implementation_index(0);
    plan = RmsNorm::Make(config, x, w, eps, y);
    require(bool(plan), "fixed RMS slot unavailable");
  }
  void run(Handle &handle) { (*plan)(handle, x, w, eps, y); }
  void verify() {
    for (auto actual : output.read()) {
      if (!(std::fabs(actual - 2.f / std::sqrt(4.f + eps)) <= 2e-5f))
        throw std::runtime_error("RMS replays differ from reference");
    }
  }
  Buffer<float> input, weight, output;
  Tensor x, w, y;
  decltype(RmsNorm::Make(std::declval<Config>(), std::declval<Tensor>(),
                        std::declval<Tensor>(), eps, std::declval<Tensor>())) plan;
};

int main(int argc, char **argv) try {
  require(argc == 2, "specify an idle device ordinal");
  const auto device = select_device(std::stoi(argv[1]));
  Stream stream;
  auto *native = static_cast<aclrtStream>(stream.value);
  Handle handle;
  handle.set_stream(stream.value);
  constexpr std::size_t small_rows = 2;
  constexpr auto small_bytes = small_rows * Rms::width * sizeof(float);
  Rms small(stream, device, small_rows);
  Rms large(stream, device, 128);
  small.run(handle);
  check(rt::StreamSynchronize(stream.value), "warm RMS slot");
  small.verify();
  require(aclmdlRICaptureBegin(native, static_cast<aclmdlRICaptureMode>(0)) == ACL_SUCCESS,
          "begin RMS graph");
  small.run(handle);
  aclmdlRI captured = nullptr;
  require(aclmdlRICaptureEnd(native, &captured) == ACL_SUCCESS, "end RMS graph");
  large.run(handle);
  check(rt::StreamSynchronize(stream.value), "grow RMS slot");
  large.verify();
  for (int i = 0; i < 2; ++i) {
    require(aclrtMemsetAsync(small.y.data(), small_bytes, 0, small_bytes, native) == ACL_SUCCESS,
            "poison the old captured output");
    require(aclmdlRIExecuteAsync(captured, native) == ACL_SUCCESS, "replay warmed RMS");
    check(rt::StreamSynchronize(stream.value), "complete replay");
    small.verify();
  }
  require(aclmdlRIDestroy(captured) == ACL_SUCCESS, "destroy RMS graph");
  std::cout << "PASS F43 RMSNorm warm, capture, eager growth and two replays\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
