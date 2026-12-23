#include <cnrt.h>
#include <infini/ops/testing/rms_norm_suite.h>
#if defined(PILOT_OLD_SDK) || defined(PILOT_LEGACY_API)
#include <infini/ops.h>
#else
#include <infini/ops/contracts/rms_norm.h>
#endif
#include <array>
#include <fstream>
#include <iostream>
#include <set>
#include <cstdio>

namespace {
using namespace infini::ops::testing;
using Tensor = infini::rt::TensorView;
using Device = infini::rt::Device;
using DataType = infini::rt::DataType;
void check(cnrtRet_t result, const char *operation) {
  if (result != cnrtSuccess)
    throw std::runtime_error(std::string(operation) + ": " + std::to_string(int(result)));
}
struct Buffer {
  void *data = nullptr;
  std::size_t bytes;
  explicit Buffer(std::size_t n) : bytes(n) { check(cnrtMalloc(&data, bytes), "allocate"); }
  ~Buffer() { if (data) cnrtFree(data); }
  Buffer(const Buffer &) = delete;
  void put(const std::vector<float> &v) {
    rms_require(v.size() * sizeof(float) == bytes, "upload size");
    check(cnrtMemcpy(data, const_cast<float *>(v.data()), bytes, cnrtMemcpyHostToDev), "upload");
  }
  std::vector<float> get() const {
    std::vector<float> v(bytes / sizeof(float));
    check(cnrtMemcpy(v.data(), data, bytes, cnrtMemcpyDevToHost), "download");
    return v;
  }
};
struct Stream {
  cnrtQueue_t value = nullptr;
  Stream() { check(cnrtQueueCreate(&value), "queue create"); }
  ~Stream() { if (value) { cnrtQueueSync(value); cnrtQueueDestroy(value); } }
};
Tensor view(Buffer &b, const RmsNormLayout &layout, const Device &device) {
  return Tensor(static_cast<float *>(b.data) + layout.offset, layout.shape,
                DataType::kFloat32, device, layout.strides);
}
void dump(std::ofstream &raw, const std::vector<float> &v) {
  raw.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float));
  rms_require(bool(raw), "raw output write");
}
void run_fixture(const RmsNormFixture &f, const Device &device, std::ofstream &raw,
                 std::size_t &checks) {
  auto input = rms_fixture_input<float>(f), weight = rms_fixture_weight<float>(f.input.shape.back());
  auto initial = rms_fixture_initial<float>(f);
  if (f.alias) initial = input;
  auto oracle = rms_reference(input, weight, initial, f.input, f.output, f.eps);
  Buffer x(input.size() * sizeof(float)), w(weight.size() * sizeof(float)), y(initial.size() * sizeof(float));
  x.put(input); w.put(weight); y.put(initial);
  Stream stream, second;
  auto a = view(x, f.input, device);
  Tensor b(w.data, {f.input.shape.back()}, DataType::kFloat32, device);
  auto c = f.alias ? a : view(y, f.output, device);
#if defined(PILOT_OLD_SDK) || defined(PILOT_LEGACY_API)
  const auto config = infini::ops::RmsNorm::DefaultConfig(device.type());
  rms_require(config.implementation_index() == 0, "old slot0 unchanged");
  rms_require(infini::ops::RmsNorm::CanMake(config, a, b, f.eps, c), "old CanMake");
  auto plan = infini::ops::RmsNorm::Make(config, a, b, f.eps, c);
  rms_require(!plan->capture_safe(), "old capture false");
  Buffer workspace(plan->workspace_size_in_bytes());
  infini::ops::Handle handle;
  handle.set_stream(stream.value); handle.set_workspace(workspace.data);
  handle.set_workspace_size_in_bytes(workspace.bytes);
  infini::ops::RmsNorm::Call(handle, config, a, b, f.eps, c);
#else
  using C = infini::ops::contracts::RmsNorm;
  const auto &registry = infini::ops::sdk::global_registry();
  const infini::ops::Policy policy{std::string("pilot.cambricon.rms_norm.0:") + C::hash};
  infini::ops::Context context(device); context.stream = stream.value;
  rms_require(bool(registry.can_prepare<C>(context, {a,b,c}, {f.eps}, policy)), "new can_prepare");
  auto plan = registry.prepare<C>(context, {a,b,c}, {f.eps}, policy);
  rms_require(plan.provider_id() == policy.provider_id && !plan.capture_safe(), "new explicit provider/capture false");
  Buffer workspace(plan.workspace_size_in_bytes());
  context.workspace = workspace.data; context.workspace_size_in_bytes = workspace.bytes;
  plan.run(context, {a,b,c});
#endif
  check(cnrtQueueSync(stream.value), "first queue sync");
  auto got = f.alias ? x.get() : y.get();
  rms_check_output(got, oracle, f.output, "first independent oracle"); dump(raw, got); ++checks;
  rms_exact(w.get(), weight, "weight immutable");
  if (!f.alias) rms_exact(x.get(), input, "input immutable");
  // Rebind all buffer addresses using new views for prepared execution.
  auto input2 = rms_fixture_input<float>(f, 5);
  auto initial2 = f.alias ? input2 : initial;
  auto oracle2 = rms_reference(input2, weight, initial2, f.input, f.output, f.eps);
  Buffer x2(input2.size() * sizeof(float)), w2(weight.size() * sizeof(float)), y2(initial2.size() * sizeof(float));
  x2.put(input2); w2.put(weight); y2.put(initial2);
  auto a2 = view(x2, f.input, device);
  Tensor b2(w2.data, {f.input.shape.back()}, DataType::kFloat32, device);
  auto c2 = f.alias ? a2 : view(y2, f.output, device);
#if defined(PILOT_OLD_SDK) || defined(PILOT_LEGACY_API)
  handle.set_stream(second.value);
  // Short execution must preserve constructor epsilon.
  (*plan)(handle, a2, b2, c2);
#else
  context.stream = second.value;
  plan.run(context, {a2,b2,c2});
  bool missing_rejected = false;
  auto missing = context; missing.workspace = nullptr; missing.workspace_size_in_bytes = 0;
  try { plan.run(missing, {a2,b2,c2}); } catch (const std::invalid_argument &) { missing_rejected = true; }
  rms_require(missing_rejected, "modern missing workspace rejects");
#endif
  check(cnrtQueueSync(second.value), "rebind queue sync");
  got = f.alias ? x2.get() : y2.get();
  rms_check_output(got, oracle2, f.output, "rebind independent oracle"); dump(raw, got); ++checks;
  std::cout << "PASS " << f.name << " first+prepared-rebind capture=false\n";
}
}
int main(int argc, char **argv) {
  try {
    rms_require(argc == 3, "usage: executable EXPECTED_PCI_BDF fresh-output.raw");
    unsigned count = 0;
    check(cnrtGetDeviceCount(&count), "query visible device count");
    rms_require(count == 1, "isolated container must expose exactly one device");
    char pci[64] = {};
    check(cnrtDeviceGetPCIBusId(pci, sizeof(pci), 0), "query physical PCI identity");
    const auto pci_fields = [](const char *location) {
      std::array<unsigned, 4> fields{};
      int consumed = 0;
      rms_require(std::sscanf(location, "%x:%x:%x.%x%n", &fields[0], &fields[1],
                              &fields[2], &fields[3], &consumed) == 4 &&
                      consumed == static_cast<int>(std::string(location).size()),
                  std::string("invalid PCI identity: ") + location);
      return fields;
    };
    rms_require(pci_fields(pci) == pci_fields(argv[1]),
                std::string("unexpected physical device: ") + pci);
    std::cout << "DEVICE logical=0 pci=" << pci << " visible=" << count << '\n';
    check(cnrtSetDevice(0), "select verified device at logical0");
    std::ofstream raw(argv[2], std::ios::binary);
    rms_require(bool(raw), "raw output opened");
    const Device device(Device::Type::kCambricon, 0);
    std::size_t checks = 0, fixtures = 0;
    for (const auto &f : rms_public_fixtures()) {
      // Empty execution is not in this pilot's declared native support domain.
      if (f.name == "empty_batch") continue;
      run_fixture(f, device, raw, checks); ++fixtures;
    }
    rms_require(fixtures == 11 && checks == 22, "exact pilot coverage count");
    check(cnrtSyncDevice(), "final device sync");
    std::cout << "PASS fixtures=11 numerical_checks=22 hardware_graph_tested=false\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n'; return 1;
  }
}
