#pragma once

#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/cat.h>

#include <cstdint>
#include <cstring>
#include <numeric>

namespace cat_test {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Cat = contracts::Cat;
using Widths = std::vector<std::size_t>;

struct Storage {
  std::vector<std::uint8_t> bytes;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
  explicit Storage(std::size_t size) : bytes(size + 64, 0xa5) {
    void *ptr = nullptr;
    checked(cudaMalloc(&ptr, bytes.size()));
    device.reset(ptr);
  }
  void *at(std::size_t offset) const {
    return static_cast<char *>(device.get()) + offset;
  }
  void upload() const {
    checked(cudaMemcpy(device.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    // Finish staging before changing the host oracle or using a nonblocking stream.
    checked(cudaStreamSynchronize(nullptr));
  }
  void verify() const {
    auto actual = std::vector<std::uint8_t>(bytes.size());
    checked(cudaMemcpy(actual.data(), device.get(), bytes.size(), cudaMemcpyDeviceToHost));
    require(actual == bytes, "Cat data, read-only source or guard mismatch");
  }
};

// Copy each input row into the host oracle, including arbitrary floating-point
// bit patterns and an optional explicit padding tensor. No implicit zero fill.
struct Sample {
  std::vector<Storage> sources;
  Storage output;
  Cat::Args args;

  Sample(Device device, DataType type, const Widths &widths, std::size_t rows = 8,
         std::size_t gap = 0, unsigned shift = 0, bool repeat_last = false,
         bool zero_last = false, unsigned out_gap = 0)
      : Sample(device, type, widths, rows, gap, shift, repeat_last, zero_last, out_gap,
               std::accumulate(widths.begin(), widths.end(), std::size_t{}),
               type == DataType::kBFloat16 ? 2 : 4) {}

  void verify() const {
    output.verify();
    for (const auto &src : sources) src.verify();
  }

private:
  Sample(Device device, DataType type, const Widths &widths, std::size_t rows,
         std::size_t gap, unsigned shift, bool repeat_last, bool zero_last, unsigned out_gap,
         std::size_t total, std::size_t size)
      : output(rows * (total + out_gap) * size),
        args{{}, Tensor(output.at(16 + shift * size), {rows, total}, type, device,
                        {std::ptrdiff_t(total + out_gap), 1})} {
    output.upload();
    std::size_t column = 0;
    for (std::size_t k = 0; k < widths.size(); ++k) {
      const bool last = k + 1 == widths.size();
      const auto width = widths[k];
      const auto stride = last && repeat_last ? 0 : width + (k == 0 ? gap : 0);
      const auto offset = 16 + (k % 2 ? 0 : shift * size);
      sources.emplace_back(((rows - 1) * stride + width) * size);
      auto &src = sources.back();
      args.inputs.emplace_back(src.at(offset), std::vector<std::size_t>{rows, width}, type, device,
                               std::vector<std::ptrdiff_t>{std::ptrdiff_t(stride), 1});
      std::uint32_t seed = 19 + k + 31 * shift;
      for (std::size_t i = 0; i < src.bytes.size() - 64; ++i) {
        seed = seed * 1664525u + 1013904223u;
        src.bytes[offset + i] = (last && zero_last) ? 0 : seed >> 24;
      }
      src.upload();
      for (std::size_t row = 0; row < rows; ++row)
        std::memcpy(output.bytes.data() + 16 + (shift + row * (total + out_gap) + column) * size,
                    src.bytes.data() + offset + row * stride * size, width * size);
      column += width;
    }
  }
};
} // namespace cat_test
