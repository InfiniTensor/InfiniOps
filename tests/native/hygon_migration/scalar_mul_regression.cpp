#include <infini/ops.h>
#include <infini/rt/device_guard.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace infini::ops;
static void checked(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error("GPU operation failed");
}
struct Buffer {
  void* pointer = nullptr;
  explicit Buffer(size_t bytes) { checked(cudaMalloc(&pointer, bytes)); }
  ~Buffer() { if (pointer) cudaFree(pointer); }
};
int main() {
  size_t checks = 0;
  try {
    for (auto type : {Device::Type::kCpu, Device::Type::kHygon}) {
      Device device{type, 0};
      infini::rt::DeviceGuard guard{type, 0, true};
      for (int layout = 0; layout < 4; ++layout) {
        Tensor::Shape shape = layout == 0 ? Tensor::Shape{17, 1} :
                              layout == 1 ? Tensor::Shape{2, 3} :
                              layout == 2 ? Tensor::Shape{} : Tensor::Shape{0, 4};
        Tensor::Strides xs = layout == 0 ? Tensor::Strides{1, 1} :
                              layout == 1 ? Tensor::Strides{5, 1} :
                              layout == 2 ? Tensor::Strides{} : Tensor::Strides{4, 1};
        Tensor::Strides ys = layout == 1 ? Tensor::Strides{1, 2} : xs;
        for (int seed = 0; seed < 2; ++seed) {
          std::vector<float> input(32), output(32, -999.0f), expected = output;
          for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i) - 9 + seed) / 8;
          Buffer xgpu(128), ygpu(128);
          const bool gpu = type == Device::Type::kHygon;
          void* xp = gpu ? xgpu.pointer : input.data();
          void* yp = gpu ? ygpu.pointer : output.data();
          for (double alpha : {0.5, -2.0, 0.5}) {
            std::fill(output.begin(), output.end(), -999.0f);
            expected = output;
            if (gpu) {
              checked(cudaMemcpy(xp, input.data(), 128, cudaMemcpyHostToDevice));
              checked(cudaMemcpy(yp, output.data(), 128, cudaMemcpyHostToDevice));
            }
            Tensor x(xp, shape, DataType::kFloat32, device, xs);
            Tensor y(yp, shape, DataType::kFloat32, device, ys);
            Handle handle;
            Config config;
            config.set_implementation_index(8);
            Mul::Call(handle, config, x, alpha, y);
            if (gpu) checked(cudaMemcpy(output.data(), yp, 128, cudaMemcpyDeviceToHost));
            const size_t rows = layout == 0 ? 17 : layout == 1 ? 2 : layout == 2 ? 1 : 0;
            const size_t cols = layout == 1 ? 3 : 1;
            for (size_t r = 0; r < rows; ++r)
              for (size_t c = 0; c < cols; ++c) {
                const auto ix = layout == 2 ? 0 : r * xs[0] + c * xs[1];
                const auto iy = layout == 2 ? 0 : r * ys[0] + c * ys[1];
                expected[iy] = input[ix] * static_cast<float>(alpha);
              }
            if (output != expected) throw std::runtime_error("scalar Mul result or output canary mismatch");
            ++checks;
          }
        }
      }
    }
    std::cout << "{\"passed\":true,\"checks\":" << checks << "}\n";
  } catch (const std::exception&) {
    std::cout << "{\"passed\":false,\"checks\":" << checks << "}\n";
    return 1;
  }
}
