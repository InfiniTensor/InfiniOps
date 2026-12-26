#include "device.h"
#include <infini/ops/contracts/softmax_backward.h>
#include <cnnl.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::SoftmaxBackward;
const Device device(Device::Type::kCambricon, 0);

void cnnl_check(cnnlStatus_t status) {
  require(status == CNNL_STATUS_SUCCESS, "CNNL reference failed");
}

// Preserve the original [prefix, axis, suffix] descriptor. In particular,
// LOW_DIMENSION and a reduction over a flattened row need not round alike.
void reference(cnrtQueue_t queue, const Op::Args &a, float *dst, int rows, int width, int inner) {
  cnnlHandle_t raw_handle = nullptr;
  cnnl_check(cnnlCreate(&raw_handle));
  std::unique_ptr<std::remove_pointer_t<cnnlHandle_t>, decltype(&cnnlDestroy)>
      handle(raw_handle, cnnlDestroy);
  cnnl_check(cnnlSetQueue(handle.get(), queue));
  cnnlTensorDescriptor_t raw_desc = nullptr;
  cnnl_check(cnnlCreateTensorDescriptor(&raw_desc));
  std::unique_ptr<std::remove_pointer_t<cnnlTensorDescriptor_t>, decltype(&cnnlDestroyTensorDescriptor)>
      desc(raw_desc, cnnlDestroyTensorDescriptor);
  const int64_t dims[] = {rows, width, inner}, strides[] = {width * inner, inner, 1};
  cnnl_check(cnnlSetTensorDescriptorEx_v2(desc.get(), CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT,
                                         3, dims, strides));
  cnnl_check(cnnlSoftmaxBackward(handle.get(), CNNL_SOFTMAX_ACCURATE,
      CNNL_SOFTMAX_MODE_MEDIUM_DIMENSION, nullptr, desc.get(), a.output.data(),
      desc.get(), a.grad_output.data(), nullptr, desc.get(), dst));
  check(cnrtQueueSync(queue));
}

void exercise(Context &ctx, int rows, int width, int inner, int dim) {
  constexpr int pad = 3;
  const int heads = rows == 65536 ? 16 : 1;
  const int offset = heads == 16 ? 64 : pad;
  const int n = rows * width * inner;
  const int chunk = std::min(n, 256 * width * inner);
  const Tensor::Shape shape{1, std::size_t(heads), std::size_t(rows / heads),
                            std::size_t(width * inner)};
  const Tensor::Shape nonlast{1, std::size_t(rows), std::size_t(width), std::size_t(inner)};
  Buffer g((n + 2 * offset) * sizeof(float)), p(g.bytes), out(g.bytes), ref(g.bytes);
  auto data = [&](Buffer &b) { return static_cast<float *>(b.data) + offset; };
  auto view = [&](Buffer &b) {
    return Tensor(data(b), inner == 1 ? shape : nonlast, DataType::kFloat32, device);
  };
  const Op::Args args{view(g), view(p), view(out)};
  auto plan = sdk::global_registry().prepare<Op>(ctx, args, {dim});
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");

  // Bound host memory even for the full 1 GiB tensor. Vary the last element
  // of each block so an erroneous repeated load or store cannot go unnoticed.
  std::vector<float> dy(chunk), y(chunk), actual(chunk), expected(chunk);
  std::mt19937 rng(143);
  for (int i = 0; i < chunk; ++i) {
    dy[i] = (int(rng() >> 8) - 8388608) * 0x1p-22f;
    y[i] = (rng() >> 8) * 0x1p-35f;
  }
  if (width == 4096 && inner == 1) {
    // Even columns lose 1 between 2^24 and -2^24. The odd 1 survives.
    std::fill_n(dy.begin(), width, 0.f);
    std::fill_n(y.begin(), width, 0x1p-12f);
    dy[0] = 0x1p24f;
    dy[1] = dy[2] = 1.f;
    dy[4] = -0x1p24f;
    const float special[] = {-0.f, 0.f, std::numeric_limits<float>::denorm_min(),
                             std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(),
                             std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()};
    int row = 1;
    for (float value : special) {
      dy[row * width + width - 1] = value;
      y[row * width + width - 1] = row % 2 ? 0.f : 1.f;
      ++row;
    }
  }
  auto put = [](float *dst, float *src, int count) {
    check(cnrtMemcpy(dst, src, count * sizeof(float), cnrtMemcpyHostToDev));
  };
  auto read = [](float *dst, float *src, int count) {
    check(cnrtMemcpy(dst, src, count * sizeof(float), cnrtMemcpyDevToHost));
  };
  std::vector<float> guard(offset, -73.f);
  for (auto *b : {&g, &p, &out, &ref}) {
    put(data(*b) - offset, guard.data(), offset);
    put(data(*b) + n, guard.data(), offset);
  }
  for (int i = 0; i < n; i += chunk) {
    int count = std::min(n - i, chunk);
    dy[chunk - 1] = float(i / chunk);
    put(data(g) + i, dy.data(), count);
    put(data(p) + i, y.data(), count);
  }
  auto queue = static_cast<cnrtQueue_t>(ctx.stream);
  reference(queue, args, data(ref), rows, width, inner);
  plan.run(ctx, args);
  check(cnrtQueueSync(queue));
  for (int i = 0; i < n; i += chunk) {
    int count = std::min(n - i, chunk);
    read(expected.data(), data(ref) + i, count);
    read(actual.data(), data(out) + i, count);
    require(!std::memcmp(expected.data(), actual.data(), count * sizeof(float)), "FP32 bits differ");
    if (i == 0 && rows == 65536)
      require(actual[5] == -0x1p-24f, "cancellation order changed");
    dy[chunk - 1] = float(i / chunk);
    read(actual.data(), data(g) + i, count);
    require(!std::memcmp(actual.data(), dy.data(), count * sizeof(float)), "grad_output changed");
    read(actual.data(), data(p) + i, count);
    require(!std::memcmp(actual.data(), y.data(), count * sizeof(float)), "output changed");
  }
  for (auto *b : {&g, &p, &out, &ref}) {
    for (int index : {-offset, n}) {
      read(actual.data(), data(*b) + index, offset);
      require(std::equal(guard.begin(), guard.end(), actual.begin()), "guard changed");
    }
  }
  std::cout << "PASS " << rows << "x" << width << "x" << inner << " dim=" << dim
            << " " << plan.provider_id() << std::endl;
}
} // namespace

int main() try {
  use_isolated_card();
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  for (int rows : {255, 256, 257, 4097, 65536})
    exercise(ctx, rows, 4096, 1, rows % 2 ? 3 : -1);
  for (int width : {4095, 4097})
    exercise(ctx, 257, width, 1, -1);
  exercise(ctx, 17, 4096, 3, -2);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
