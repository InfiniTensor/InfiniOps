// Standalone regression against an installed Hygon LayerNorm SDK.
#include <infini/ops/contracts/layer_norm_backward.h>
#include "../cuda_eager_fixture.h"
#include <cstdint>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using B = contracts::LayerNormBackward;
using Values = std::vector<float>;

// The fixture stores 32-bit words. All inputs and checked outputs are exactly BF16.
Values pack(const Values &v) {
  Values words(v.size() / 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    std::uint32_t bits;
    std::memcpy(&bits, &v[i], sizeof(bits));
    const auto high = static_cast<std::uint16_t>(bits >> 16);
    std::memcpy(reinterpret_cast<char *>(words.data()) + 2 * i, &high, sizeof(high));
  }
  return words;
}

float get(const Values &words, unsigned i) {
  std::uint16_t high;
  std::memcpy(&high, reinterpret_cast<const char *>(words.data()) + 2 * i, sizeof(high));
  const auto bits = static_cast<std::uint32_t>(high) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void check_case(Context &ctx, unsigned width, int mask, unsigned rows = 128) {
  // At 1152 columns a residual of nine gives an exactly representable
  // 2 * 9 / 1152 = 1/64. A strided reduction would retain only eight.
  const float residual = mask == 1 && width == 1152 ? 9.f : 1.f;
  const unsigned residual_index = mask == 1 ? 128 : (rows == 128 ? 32 : rows - 1);
  const unsigned size = rows * width;
  Values x(size), dy(size);
  // With eps=0 every row has mean=0 and rstd=1. In row/column order
  // the large pair cancels before the small residual is added.
  for (unsigned i = 0; i < rows; ++i) {
    for (unsigned j = 0; j < width; ++j) {
      x[i * width + j] = j < width / 2 ? 1.f : -1.f;
      const unsigned k = mask == 1 ? j : i;
      if (k == 0) dy[i * width + j] = 0x1p26f;
      if (k == 1) dy[i * width + j] = -0x1p26f;
      if (k == residual_index) dy[i * width + j] = residual;
    }
  }
  Buffer input(pack(x)), grad(pack(dy)), mean(Values(rows, 0.f)), inv(Values(rows, 1.f));
  Buffer dx(Values(size / 2, -1)), dw(Values(width / 2, -1)), db(Values(width / 2, -1));
  const auto dev = ctx.device;
  const auto t = DataType::kBFloat16;
  B::Args args{Tensor(grad.data.get(), {rows, width}, t, dev),
               Tensor(input.data.get(), {rows, width}, t, dev),
               Tensor(mean.data.get(), {rows, 1}, DataType::kFloat32, dev),
               Tensor(inv.data.get(), {rows, 1}, DataType::kFloat32, dev),
               std::nullopt, std::nullopt, std::nullopt, std::nullopt};
  if (mask & 1) args.grad_input.emplace(Tensor(dx.data.get(), {rows, width}, t, dev));
  if (mask & 2) args.grad_weight.emplace(Tensor(dw.data.get(), {width}, t, dev));
  if (mask & 4) args.grad_bias.emplace(Tensor(db.data.get(), {width}, t, dev));
  const B::Attrs attrs{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
  auto plan = sdk::global_registry().prepare<B>(ctx, args, attrs);
  require(plan.provider_id() == std::string("hygon.dtk.layer_norm_backward:") + B::hash, "provider");
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  const auto bias = db.read(), weight = dw.read(), input_grad = dx.read();
  for (unsigned j = 0; j < width; ++j) {
    if (mask & 4) require(get(bias, j) == 1.f, "grad_bias lost residual");
    if (mask & 2) require(get(weight, j) == x[j], "grad_weight lost residual");
  }
  if (mask == 1) {
    // Both sums equal residual. The three nonzero gradients round back
    // to their original BF16 values. The second half has zero correction.
    for (unsigned i = 0; i < rows; ++i)
      for (unsigned j = 0; j < width; ++j) {
        const auto index = i * width + j;
        const float expected = j < width / 2 && dy[index] == 0 ? -2.f * residual / width : dy[index];
        require(get(input_grad, index) == expected, "grad_input lost residual");
      }
  }
  if (mask == 7) {
    // A constant upstream gradient per row cancels exactly, including
    // the lone nonzero row at the end of the last parameter tile.
    for (unsigned i = 0; i < size; ++i)
      require(get(input_grad, i) == 0.f, "constant grad_input");
  }
  std::cout << "PASS BF16 width=" << width << " rows=" << rows << " mask=" << mask << std::endl;
}
} // namespace

int main() {
  int count;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose one Hygon device");
  checked(cudaSetDevice(0));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = stream.handle;
  for (int width : {1024, 1152})
    for (int mask : {4, 2, 6, 7}) check_case(ctx, width, mask);
  check_case(ctx, 1024, 1);
  check_case(ctx, 1024, 1, 1025);
  check_case(ctx, 1152, 1, 1025);
  for (int width : {1024, 1152})
    for (int mask : {2, 4, 6, 7}) check_case(ctx, width, mask, 1025);
}
