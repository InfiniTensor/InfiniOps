#include <infini/ops.h>
#ifdef HYGON_GEMM_MODERN
#include <infini/ops/contracts/gemm.h>
#endif

#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
namespace fs = std::filesystem;

constexpr std::size_t side = 64, row_stride = 72, batch_stride = side * row_stride + 8;
constexpr float guard = -99.f;

std::vector<float> input(float first, float second) {
  std::vector<float> values(2 * batch_stride, guard);
  for (std::size_t row = 0; row < side; ++row) {
    std::fill_n(values.data() + row * row_stride, side, first);
    std::fill_n(values.data() + batch_stride + row * row_stride, side, second);
  }
  return values;
}

void record(const fs::path &directory, const char *name, const Buffer &buffer) {
  const auto values = buffer.read();
  std::ofstream file(directory / name, std::ios::binary);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.write(reinterpret_cast<const char *>(values.data()), buffer.bytes());
  file.close();
}

void exercise(Device device, const fs::path &directory) {
  const auto left = input(1.f + 0x1p-12f, -2.f - 0x1p-11f);
  const auto right = input(1.f, 1.f);
  const auto initial = input(guard, guard);
  Buffer a_data(left), b_data(right), y_data(initial), z_data(initial);
  checked(cudaStreamSynchronize(nullptr));
  const auto view = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {2, side, side}, DataType::kFloat32, device,
                  {batch_stride, row_stride, 1});
  };
  const auto a = view(a_data), b = view(b_data), y = view(y_data), z = view(z_data);
  Stream first, second;
  Handle first_handle, second_handle;
  first_handle.set_stream(first.handle);
  second_handle.set_stream(second.handle);

  const auto config = Gemm::DefaultConfig(device.type());
  require(config.implementation_index() == 0 && Gemm::CanMake(config, a, b, y),
          "legacy default GEMM slot or support changed");
  GemmConfig strict(GemmConfig::Fp32Precision::FullFp32);
  strict.set_implementation_index(0);
  const std::optional<Tensor> no_addend;
  require(Gemm::CanMake(config, a, b, no_addend, 1.f, 0.f, 0, 0, y) &&
              !Gemm::CanMake(strict, a, b, no_addend, 1.f, 0.f, 0, 0, y),
          "legacy slot unexpectedly acquired a FullFp32 config");
  Gemm::Call(first_handle, config, a, b, y);
  checked(cudaStreamSynchronize(first.handle));
  record(directory, "legacy-call.bin", y_data);

  auto object = Gemm::Make(config, a, b, no_addend, 2.f, 5.f, 0, 0, y);
  require(object && !object->capture_safe() && object->workspace_size_in_bytes() == 0,
          "legacy prepared GEMM policy changed");
  (*object)(first_handle, a, b, y);
  checked(cudaStreamSynchronize(first.handle));
  const auto first_output = y_data.read();
  record(directory, "legacy-prepared.bin", y_data);
  (*object)(second_handle, a, b, no_addend, 0.5f, 7.f, 0, 0, z);
  checked(cudaStreamSynchronize(second.handle));
  require(y_data.read() == first_output, "legacy rebinding changed prior output");
  record(directory, "legacy-rebound.bin", z_data);

#ifdef HYGON_GEMM_MODERN
  Buffer rebound_data(initial);
  const auto rebound_out = view(rebound_data);
  Context context(device);
  context.stream = first.handle;
  for (const auto full_fp32 : {false, true}) {
    functional::GemmAttrs attrs;
    attrs.full_fp32 = full_fp32;
    auto plan = functional::prepare_gemm(context, a, b, y, attrs);
    require(plan.provider_id() == std::string("pilot.hygon.gemm.0:") + contracts::Gemm::hash &&
                !plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "typed GEMM provider or capture policy changed");
    z_data.reset(initial);
    rebound_data.reset(initial);
    checked(cudaStreamSynchronize(nullptr));
    plan.run(context, {a, b, z});
    checked(cudaStreamSynchronize(first.handle));
    const auto modern_output = z_data.read();
    Context rebound(device);
    rebound.stream = second.handle;
    plan.run(rebound, {a, b, rebound_out});
    checked(cudaStreamSynchronize(second.handle));
    require(y_data.read() == first_output && z_data.read() == modern_output &&
                rebound_data.read() == modern_output, "typed rebinding changed the output");
    record(directory, full_fp32 ? "modern-full.bin" : "modern-default.bin", rebound_data);
  }
#endif

  require(a_data.read() == left && b_data.read() == right, "GEMM modified its inputs");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "usage: hygon_gemm_public_probe ORDINAL PCI_BDF NEW_OUTPUT_DIRECTORY");
    std::size_t end = 0;
    const int ordinal = std::stoi(argv[1], &end);
    require(ordinal >= 0 && argv[1][end] == '\0', "invalid ordinal");
    char bdf[32]{};
    checked(cudaDeviceGetPCIBusId(bdf, sizeof(bdf), ordinal));
    std::string device_bdf(bdf);
    std::transform(device_bdf.begin(), device_bdf.end(), device_bdf.begin(),
                   [](unsigned char byte) { return static_cast<char>(std::tolower(byte)); });
    require(device_bdf == argv[2], "device differs from admitted PCI BDF");
    checked(cudaSetDevice(ordinal));
    const fs::path directory(argv[3]);
    require(fs::create_directory(directory), "output directory must be new");
    exercise(Device(Device::Type::kHygon, ordinal), directory);
    std::cout << "HYGON_GEMM_EAGER_COMPLETE ordinal=" << ordinal << " pci=" << device_bdf << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
