// Run the same by-value ABI probe against the frozen and migrated SDKs.
#include <infini/ops.h>
#include "dispatch_declarations.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infini::ops;
using namespace infini::ops::generated_dispatch;

namespace {
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}

class Buffer {
public:
  Buffer(Device device, Tensor::Shape shape, std::vector<float> values)
      : device_(device), shape_(std::move(shape)), host_(std::move(values)) {
    if (device_.type() == Device::Type::kNvidia) {
      check(cudaMalloc(&gpu_, host_.size() * sizeof(float)));
      check(cudaMemcpy(gpu_, host_.data(), host_.size() * sizeof(float),
                       cudaMemcpyHostToDevice));
    }
  }
  ~Buffer() {
    if (gpu_)
      cudaFree(gpu_);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  Tensor view() {
    return Tensor(gpu_ ? gpu_ : host_.data(), shape_, DataType::kFloat32, device_);
  }
  void report() {
    if (gpu_)
      check(cudaMemcpy(host_.data(), gpu_, host_.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
    for (auto value : host_) {
      if (!std::isfinite(value) || value == -999.0f)
        throw std::runtime_error("invalid or unwritten output");
      std::cout << ' ' << std::hexfloat << value;
    }
    std::cout << '\n';
  }

private:
  Device device_;
  Tensor::Shape shape_;
  std::vector<float> host_;
  float *gpu_ = nullptr;
};

template <class Call>
void probe(const char *name, Device device,
           std::vector<std::size_t> (*indices)(Device::Type), Call call) {
  if (!indices(Device::Type::kCount).empty())
    throw std::runtime_error("invalid device reported as active");
  const auto slots = indices(device.type());
  std::cout << name << " slots";
  for (auto slot : slots)
    std::cout << ' ' << slot;
  std::cout << '\n';
  for (auto slot : slots) {
    Config cfg;
    cfg.set_implementation_index(slot);
    std::cout << name << " slot=" << slot;
    call(Handle{}, cfg);
  }
}

void run(Device device) {
  std::cout << "device " << (device.type() == Device::Type::kCpu ? "cpu" : "nvidia") << '\n';
  Buffer x(device, {2, 4}, {-4, -2, -1, 0, 1, 2, 3, 4});
  Buffer y(device, {2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
  Buffer w(device, {4}, {1, 2, 3, 4});
  auto binary = [&](auto call) {
    return [&, call](const auto &h, const auto &c) {
      Buffer out(device, {2, 4}, std::vector<float>(8, -999.0f));
      call(h, c, x.view(), y.view(), out.view());
      out.report();
    };
  };
  auto unary = [&](auto call) {
    return binary([call](const auto &h, const auto &c, Tensor a, Tensor, Tensor out) {
      call(h, c, a, out);
    });
  };
  probe("Add", device, ActiveImplementationIndicesForAdd,
        binary([](const auto &h, const auto &c, Tensor a, Tensor b, Tensor out) {
          CallAdd(h, c, a, b, 2.0, out);
        }));
  probe("Mul", device, ActiveImplementationIndicesForMul, binary(CallMul));
  probe("Relu", device, ActiveImplementationIndicesForRelu, unary(CallRelu));
  probe("Sigmoid", device, ActiveImplementationIndicesForSigmoid, unary(CallSigmoid));
  probe("Silu", device, ActiveImplementationIndicesForSilu, unary(CallSilu));
  probe("Gelu", device, ActiveImplementationIndicesForGelu,
        unary([](const auto &h, const auto &c, Tensor a, Tensor out) {
          CallGelu(h, c, a, "none", out);
        }));
  probe("Softmax", device, ActiveImplementationIndicesForSoftmax,
        unary([](const auto &h, const auto &c, Tensor a, Tensor out) {
          CallSoftmax(h, c, a, -1, std::nullopt, out);
        }));
  probe("RmsNorm", device, ActiveImplementationIndicesForRmsNorm,
        unary([&](const auto &h, const auto &c, Tensor a, Tensor out) {
          CallRmsNorm(h, c, a, w.view(), 1e-6f, out);
        }));
  probe("Cat", device, ActiveImplementationIndicesForCat, [&](const auto &h, const auto &c) {
    Buffer out(device, {4, 4}, std::vector<float>(16, -999.0f));
    CallCat(h, c, {x.view(), y.view()}, 0, out.view());
    out.report();
  });
  probe("Convolution", device, ActiveImplementationIndicesForConvolution,
        [&](const auto &h, const auto &c) {
    Buffer a(device, {1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    Buffer b(device, {1, 1, 2, 2}, {2, 1, 3, 4});
    Buffer out(device, {1, 1, 2, 2}, std::vector<float>(4, -999.0f));
    CallConvolution(h, c, a.view(), b.view(), std::nullopt,
                    {1, 1}, {0, 0}, {1, 1}, false, {0, 0}, 1, out.view());
    out.report();
  });
}
} // namespace

int main() {
  run(Device{Device::Type::kCpu, 0});
  infini::rt::set_runtime_device_type(Device::Type::kNvidia);
  run(Device{Device::Type::kNvidia, 0});
}
