#include <infini/ops.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
namespace fs = std::filesystem;

void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  Stream(const Stream &) = delete;
  ~Stream() { cudaStreamDestroy(value); }
};

template <class T> struct Buffer {
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  std::size_t count;
  explicit Buffer(const std::vector<T> &values) : count(values.size()) {
    void *address = nullptr;
    check(cudaMalloc(&address, count * sizeof(T)));
    data.reset(address);
    check(cudaMemcpy(address, values.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read() const {
    std::vector<T> result(count);
    check(cudaMemcpy(result.data(), data.get(), count * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
  }
};

void record(const fs::path &directory, const char *name, const std::vector<float> &values) {
  std::ofstream file(directory / name, std::ios::binary);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
  file.close();
}

struct StridedCase {
  Buffer<std::int64_t> ids;
  Buffer<float> table, output;
  Tensor x, w, y;
  StridedCase(Device device, const std::vector<std::int64_t> &indices,
              const std::vector<float> &weights)
      : ids(indices), table(weights), output(std::vector<float>(9, -99.F)),
        x(ids.data.get(), {3}, DataType::kInt64, device, {2}),
        w(table.data.get(), {3, 2}, DataType::kFloat32, device, {3, 1}),
        y(output.data.get(), {3, 2}, DataType::kFloat32, device, {3, 1}) {}
};

template <class Object> void verify_policy(const Object &op) {
  require(op && op->workspace_size_in_bytes() == 0 && !op->capture_safe(),
          "unexpected prepared Embedding policy");
}

void exercise(Device device, const fs::path &directory) {
  const auto config = Embedding::DefaultConfig(device.type());
  require(config.implementation_index() == 0, "unexpected default Embedding slot");
  Stream first, second;
  const std::vector<std::int64_t> first_ids{2, -7, 0, -7, 2};
  const std::vector<std::int64_t> second_ids{1, -7, 1, -7, 0};
  const std::vector<float> weights{3, 4, -91, 5, 12, -92, 8, 6, -93};
  StridedCase a(device, first_ids, weights);
  StridedCase b(device, second_ids, {-3, 4, -91, 5, -12, -92, -15, 8, -93});

  Buffer<std::int32_t> scalar({2});
  Buffer<float> scalar_out({-99, -99, -99, -99});
  Tensor x(scalar.data.get(), {}, DataType::kInt32, device);
  Tensor y(scalar_out.data.get(), {2}, DataType::kFloat32, device, {2});
  auto short_op = Embedding::Make(config, x, a.w, y);
  verify_policy(short_op);
  check(cudaStreamSynchronize(nullptr));
  short_op->set_stream(first.value);
  (*short_op)(x, a.w, y);
  check(cudaStreamSynchronize(first.value));
  require(scalar.read() == std::vector<std::int32_t>{2} && a.table.read() == weights,
          "scalar lookup changed its operands");
  record(directory, "scalar.bin", scalar_out.read());

  auto padding_op = Embedding::Make(config, a.x, a.w, std::int64_t{2}, true, true, a.y);
  verify_policy(padding_op);
  check(cudaStreamSynchronize(nullptr));
  padding_op->set_stream(first.value);
  (*padding_op)(a.x, a.w, std::int64_t{2}, true, true, a.y);
  check(cudaStreamSynchronize(first.value));
  record(directory, "padding.bin", a.output.read());
  require(a.table.read() == weights, "padding lookup changed weight storage");

  const std::optional<std::int64_t> padding;
  auto op = Embedding::Make(config, a.x, a.w, padding, std::optional<double>{17.},
                            2., false, false, a.y);
  verify_policy(op);
  check(cudaStreamSynchronize(nullptr));
  op->set_stream(first.value);
  (*op)(a.x, a.w, padding, std::optional<double>{5.}, 2., false, false, a.y);
  check(cudaStreamSynchronize(first.value));
  const auto first_table = a.table.read(), first_out = a.output.read();
  record(directory, "l2-table.bin", first_table);
  record(directory, "l2-out.bin", first_out);

  op->set_stream(second.value);
  (*op)(b.x, b.w, padding, std::optional<double>{3.}, 1., false, false, b.y);
  check(cudaStreamSynchronize(second.value));
  record(directory, "l1-table.bin", b.table.read());
  record(directory, "l1-out.bin", b.output.read());
  require(a.table.read() == first_table && a.output.read() == first_out,
          "rebound invocation changed the previous addresses");
  require(a.ids.read() == first_ids && b.ids.read() == second_ids,
          "Embedding changed index storage");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "usage: hygon_embedding_probe ORDINAL PCI_BDF NEW_OUTPUT_DIRECTORY");
    std::size_t end = 0;
    const auto ordinal = std::stoi(argv[1], &end);
    require(ordinal >= 0 && argv[1][end] == '\0', "invalid device ordinal");
    char bdf[32]{};
    check(cudaDeviceGetPCIBusId(bdf, sizeof(bdf), ordinal));
    std::string device_bdf(bdf);
    std::transform(device_bdf.begin(), device_bdf.end(), device_bdf.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    require(device_bdf == argv[2], "device differs from admitted PCI BDF");
    check(cudaSetDevice(ordinal));
    const fs::path directory(argv[3]);
    require(fs::create_directory(directory), "output directory must be new");
    exercise(Device(Device::Type::kHygon, ordinal), directory);
    std::cout << "HYGON_EMBEDDING_EAGER_COMPLETE ordinal=" << ordinal << " pci=" << device_bdf << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
