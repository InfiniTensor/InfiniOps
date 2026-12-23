#include <infini/ops/contracts/copy.h>
#include <infini/ops/testing/unary_suite.h>
#include <infini/rt/device_guard.h>

#ifdef INFINIOPS_TEST_LEGACY_COPY
#include <infini/ops.h>
#endif

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using testing::UnaryCase;
namespace rt = infini::rt::runtime;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(rt::Error result, const char *message) {
  if (result != rt::kSuccess)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(int(result)));
}

struct Stream {
  rt::Stream value{};
  Stream() { check(rt::StreamCreate(&value), "create stream"); }
  ~Stream() { rt::StreamDestroy(value); }
  void wait() const { check(rt::StreamSynchronize(value), "synchronize stream"); }
};

class Buffer {
public:
  Buffer(const Stream &stream, std::size_t count) : stream_(stream), count_(count) {
    check(rt::Malloc(&data_, count_ * sizeof(float)), "allocate device storage");
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() {
    rt::StreamSynchronize(stream_.value);
    rt::Free(data_);
  }
  void put(const std::vector<float> &values) const {
    require(values.size() == count_, "invalid fixture size");
    check(rt::MemcpyAsync(data_, values.data(), count_ * sizeof(float),
                          rt::kMemcpyHostToDevice, stream_.value), "upload fixture");
    stream_.wait();
  }
  std::vector<float> get() const {
    std::vector<float> values(count_);
    check(rt::MemcpyAsync(values.data(), data_, count_ * sizeof(float),
                          rt::kMemcpyDeviceToHost, stream_.value), "download result");
    stream_.wait();
    return values;
  }
  Tensor view(Device device, const Tensor::Shape &shape, const Tensor::Strides &strides,
              DataType type = DataType::kFloat32) const {
    return Tensor(data_, shape, type, device, strides);
  }

private:
  const Stream &stream_;
  const std::size_t count_;
  void *data_{};
};

void run_case(const UnaryCase &fixture, const Context &context, const Stream &stream) {
  const auto device = context.device;
  Buffer input(stream, fixture.input.size()), output(stream, fixture.initial.size());
  input.put(fixture.input);
  output.put(fixture.initial);
  const auto x = input.view(device, fixture.input_shape, fixture.input_strides);
  const auto y = output.view(device, fixture.output_shape, fixture.output_strides);
#ifdef INFINIOPS_TEST_LEGACY_COPY
  const auto config = Copy::DefaultConfig(device.type());
  require(config.implementation_index() == 0, "legacy Copy slot changed");
  require(Copy::CanMake(config, x, true, y), "legacy CanMake rejected fixture");
  auto legacy_plan = Copy::Make(config, x, true, y);
  require(!legacy_plan->capture_safe() && legacy_plan->workspace_size_in_bytes() == 0,
          "legacy Copy preparation metadata changed");
  Handle handle;
  handle.set_stream(stream.value);
  Copy::Call(handle, config, x, true, y);
  const auto legacy = output.get();
  testing::check_unary_storage(fixture, input.get(), legacy);

  output.put(fixture.initial);
#endif
  functional::copy(context, x, y, {true});
  const auto immediate = output.get();
  testing::check_unary_storage(fixture, input.get(), immediate);
  require(immediate == fixture.expected, "Copy output differs from the exact fixture");
#ifdef INFINIOPS_TEST_LEGACY_COPY
  require(immediate == legacy, "modern functional output differs from legacy Copy");
#endif

  auto plan = functional::prepare_copy(context, x, y, {true});
  require(!plan.capture_safe(), "MetaX Copy preparation does not qualify device capture");
  Buffer moved_input(stream, fixture.input.size()), moved_output(stream, fixture.initial.size());
  moved_input.put(fixture.input);
  moved_output.put(fixture.initial);
  const auto rebound_x = moved_input.view(device, fixture.input_shape, fixture.input_strides);
  const auto rebound_y = moved_output.view(device, fixture.output_shape, fixture.output_strides);
  // A plan that mistakenly reused the prepare-time input address would now
  // copy different data even though both views still have identical metadata.
  input.put(std::vector<float>(fixture.input.size(), -113.f));
#ifdef INFINIOPS_TEST_LEGACY_COPY
  (*legacy_plan)(handle, rebound_x, true, rebound_y);
  testing::check_unary_storage(fixture, moved_input.get(), moved_output.get());
  require(moved_output.get() == immediate, "legacy Make did not rebind Copy addresses");
  moved_output.put(fixture.initial);
#endif
  plan.call(context, {rebound_x, rebound_y});
  const auto rebound = moved_output.get();
  testing::check_unary_storage(fixture, moved_input.get(), rebound);
  require(rebound == immediate, "rebound Plan differs from immediate Copy");
  functional::copy(context, rebound_y, rebound_y);
  require(moved_output.get() == rebound, "exact input alias changed Copy output");

  const auto half_x = input.view(device, fixture.input_shape, fixture.input_strides, DataType::kFloat16);
  const auto half_y = output.view(device, fixture.output_shape, fixture.output_strides, DataType::kFloat16);
  require(!sdk::global_registry().can_prepare<contracts::Copy>(context, {half_x, half_y}, {true}),
          "unqualified dtype exposed in the modern MetaX Copy domain");
}
} // namespace

#ifdef METAX_COPY_PYTHON_HOST
extern "C" int run_metax_copy_cases(int index) {
#else
int main(int argc, char **argv) {
#endif
  try {
#ifndef METAX_COPY_PYTHON_HOST
    require(argc == 2, "supply the approved physical device index");
    const int index = std::stoi(argv[1]);
#endif
    const Device device(Device::Type::kMetax, index);
    infini::rt::DeviceGuard guard(device.type(), index, true);
    Stream stream;
    Context context(device);
    context.stream = stream.value;
    const auto providers = sdk::global_registry().provider_ids<contracts::Copy>(device.type());
    require(providers == std::vector<std::string>{std::string("pilot.metax.copy.0:") + contracts::Copy::hash},
            "wrong provider for modern MetaX Copy");
    const std::vector<UnaryCase> fixtures{
        {{1, -2, 3, 4, -5, 6}, {-71, -71, -71, -71, -71, -71, -71, -71},
         {1, -2, 3, 4, -5, 6, -71, -71}, {2, 3}, {2, 3}, {3, 1}, {3, 1}},
        {{1, -2, 3, 91, 91, 4, -5, 6}, std::vector<float>(12, -71),
         {1, -2, 3, -71, -71, -71, 4, -5, 6, -71, -71, -71}, {2, 3}, {2, 3}, {5, 1}, {6, 1}},
        {{1, 4, -2, -5, 3, 6}, std::vector<float>(8, -71),
         {1, -2, 3, -71, 4, -5, 6, -71}, {2, 3}, {2, 3}, {1, 2}, {4, 1}},
        {{1, -2, 3, 4, -5, 6}, std::vector<float>(6, -37),
         {1, 4, -37, 1, 4, -37}, {1, 2}, {2, 2}, {1, 3}, {3, 1}},
    };
    for (const auto &fixture : fixtures)
      run_case(fixture, context, stream);
    std::cout << "PASS metax copy cases=" << fixtures.size()
              << " functional+prepared_rebind+exact_alias dtype_guard capture_safe=false"
#ifdef INFINIOPS_TEST_LEGACY_COPY
              << " legacy_call+make_rebind"
#endif
              << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
