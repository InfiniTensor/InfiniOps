// Standalone test for a Hygon ATen SDK linked with the DTK torch runtime.
#include <infini/ops/contracts/rms_norm_backward.h>
#include <infini/rt/device_guard.h>
#include "../cuda_eager_fixture.h"

#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::RmsNormBackward;
using BF = infini::rt::BFloat16;

struct Array {
  std::vector<BF> host;
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};

  Array(std::size_t size, float fill) : host(size, BF::FromFloat(fill)) {
    void *ptr = nullptr;
    checked(cudaMalloc(&ptr, bytes()));
    data.reset(ptr);
  }
  std::size_t bytes() const { return host.size() * sizeof(BF); }
  void *upload() {
    checked(cudaMemcpy(data.get(), host.data(), bytes(), cudaMemcpyHostToDevice));
    return data.get();
  }
  void download() {
    checked(cudaMemcpy(host.data(), data.get(), bytes(), cudaMemcpyDeviceToHost));
  }
};

void ordered(Context ctx, std::size_t rows) {
  constexpr std::size_t width = 2560;
  Array x(rows * width, 1), dy(rows * width, 0), w(width, 0);
  Array dx(rows * width, -9), dw(width, -9);
  Buffer inv(std::vector<float>(rows, 1.f));

  // Lane zero sees 2^26, 1, -2^26 in order and loses the unit.
  // Lane one then supplies the surviving unit. Exercise this separately
  // along rows (8 lanes) and columns (512 lanes).
  for (std::size_t col = 0; col < width; ++col) {
    dy.host[col] = BF::FromFloat(0x1p26f);
    dy.host[8 * width + col] = BF::FromFloat(1);
    dy.host[16 * width + col] = BF::FromFloat(-0x1p26f);
    dy.host[width + col] = BF::FromFloat(1);
  }
  const auto last = (rows - 1) * width;
  dy.host[last] = BF::FromFloat(0x1p26f);
  dy.host[last + 512] = BF::FromFloat(1);
  dy.host[last + 1024] = BF::FromFloat(-0x1p26f);
  dy.host[last + 1] = BF::FromFloat(1);

  const auto dev = ctx.device;
  const auto bf = DataType::kBFloat16;
  Op::Args a{Tensor(dy.upload(), {rows, width}, bf, dev),
             Tensor(x.upload(), {rows, width}, bf, dev),
             Tensor(w.upload(), {width}, bf, dev),
             Tensor(inv.data.get(), {rows}, DataType::kFloat32, dev),
             Tensor(dx.upload(), {rows, width}, bf, dev),
             Tensor(dw.upload(), {width}, bf, dev)};
  const Op::Attrs attrs{1.e-6f, 1};
  auto plan = functional::prepare_rms_norm_backward_args(ctx, a, attrs);
  require(plan.provider_id() == std::string("aten.") + Op::key, "unexpected RMSNorm provider");
  plan.run(ctx, a);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  dx.download();
  dw.download();
  for (std::size_t col = 0; col < width; ++col) {
    const float tail = dy.host[last + col].ToFloat();
    require(dw.host[col].ToFloat() == BF::FromFloat(1.f + tail).ToFloat(), "dw reduction order");
    const auto expected = BF::FromFloat(tail - 1.f / width);
    require(dx.host[last + col].ToFloat() == expected.ToFloat(), "dx reduction order");
  }
  for (std::size_t i = 0; i < last; ++i)
    require(dx.host[i].ToFloat() == 0.f, "constant gradient row");
}
} // namespace

int main() {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose one Hygon device");
  infini::rt::DeviceGuard active(Device::Type::kHygon, 0, true);
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = stream.handle;
  for (auto rows : {316, 327, 330, 362}) ordered(ctx, rows);
  std::cout << "PASS ordered Hygon OFFSET RMSNorm gradients\n";
}
