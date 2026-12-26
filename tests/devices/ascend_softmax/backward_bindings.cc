// Execute the original four-dimensional request. Splitting it into small
// independent plans misses the vendor's full-size descriptor and tiling.
#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/softmax_backward.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Op = contracts::SoftmaxBackward;
using Values = std::vector<float>;
constexpr auto fp32 = DataType::kFloat32;
constexpr float sentinel = -93.f;

void unchanged(const Buffer<float> &buffer, const Values &expected) {
  const auto actual = buffer.read();
  require(!std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)),
          "modified input or guard");
}

// Dyadic probabilities and small integer gradients keep the finite dot
// products exact in FP32, independently of the reduction tree.
void inputs(float *g, float *p, size_t width, size_t key) {
  const auto inf = std::numeric_limits<float>::infinity();
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  size_t n = 1;
  while (n <= width / 2) n *= 2;
  const auto kind = key % 13;
  for (size_t j = 0; j < width; ++j) {
    g[j] = float(int((key * 17 + j * 7) % 31) - 15);
    p[j] = j < n ? 1.f / n : 0.f;
    if (kind == 0 || kind == 1) p[j] = 0.f;
    if (kind == 2) p[j] = j + 1 == width ? 1.f : 0.f;
    if (kind == 3) g[j] = j % 2 ? 0.f : -0.f;
    if (kind == 4) p[j] = j == 0 ? .25f : j + 1 == width ? .75f : 0.f;
  }
  if (kind == 1) g[width - 1] = inf; // zero times infinity must participate
  if (kind == 5) g[n / 2] = -inf;
  if (kind == 6) p[width - 1] = nan;
  if (kind == 7) g[0] = nan;
}

void verify(const Values &got, size_t x, const Values &grad, size_t g,
            const Values &prob, size_t p, size_t rows, size_t width) {
  for (size_t i = 0; i < got.size(); ++i)
    if (i < x || i >= x + rows * width) require(got[i] == sentinel, "output guard");
  for (size_t r = 0; r < rows; ++r) {
    double dot = 0;
    for (size_t j = 0; j < width; ++j)
      dot += double(grad[g + j]) * prob[p + j];
    for (size_t j = 0; j < width; ++j) {
      const float expected = float(prob[p + j] * (grad[g + j] - dot));
      const auto value = got[x + j];
      if (!(std::isnan(expected) ? std::isnan(value) : value == expected))
        throw std::runtime_error("gradient mismatch at row " + std::to_string(r) +
                                 " column " + std::to_string(j));
    }
    x += width;
    g += width;
    p += width;
  }
}

void exercise(Device device, size_t heads, size_t length, size_t width, int64_t dim) {
  Stream first, second;
  Context c(device);
  c.stream = first.value;
  const Tensor::Shape shape{1, heads, length, width};
  const auto rows = heads * length, count = rows * width;
  Tensor meta(nullptr, shape, fp32, device);
  auto plan = functional::prepare_softmax_backward(c, meta, meta, meta, {dim});
  require(plan.provider_id() == std::string("ascend.aclnn.softmax_backward:") + Op::hash,
          "expected native FP32 backward");
  auto view = [&](const Buffer<float> &b, size_t offset, int byte = 0) {
    const auto base = b.view(device, {count + 64}, fp32);
    auto *data = static_cast<char *>(const_cast<void *>(base.data()));
    return Tensor(data + offset * sizeof(float) + byte, shape, fp32, device);
  };
  for (unsigned pass = 0; pass < 2; ++pass) {
    c.stream = pass ? second.value : first.value;
    const size_t g = pass ? 9 : 8, p = pass ? 11 : 8, x = pass ? 15 : 8;
    Values grad(count + 64, 17.f), prob(count + 64, 29.f);
    for (size_t r = 0; r < rows; ++r)
      inputs(&grad[g + r * width], &prob[p + r * width], width, r + 5 * pass);
    Buffer<float> dy(c.stream, grad), y(c.stream, prob);
    Buffer<float> dx(c.stream, Values(count + 64, sentinel));
    const auto a = view(dy, g), b = view(y, p), out = view(dx, x);
    const Op::Args args{a, b, out};
    auto reject = [&](const Op::Args &bad) {
      require(!plan.run_if_supported(c, bad, {dim}), "accepted invalid storage");
    };
    reject({a, b, a});
    reject({a, b, b});
    reject({a, b, view(dy, g + 1)});
    reject({a, b, view(y, p - 1)});
    reject({view(dy, g, 1), b, out});
    reject({a, view(y, p, 1), out});
    reject({a, b, view(dx, x, 1)});
    require(!plan.run_if_supported(c, args, {2}), "changed axis");
    Context missing = c;
    missing.stream = nullptr;
    require(!plan.run_if_supported(missing, args, {dim}), "missing stream");
    plan.run(c, args);
    check(rt::StreamSynchronize(c.stream), "complete before stream change");
    verify(dx.read(), x, grad, g, prob, p, rows, width);
    if (rows < 1024) {
      // Two reads may share storage. Rebind dy and dx on the same stream.
      Buffer<float> other(c.stream, Values(count + 64, sentinel));
      plan.run(c, {b, b, view(other, x)});
      check(rt::StreamSynchronize(c.stream), "aliased inputs");
      verify(other.read(), x, prob, p, prob, p, rows, width);
    }
    unchanged(dy, grad);
    unchanged(y, prob);
    std::cout << "PASS " << plan.provider_id() << " rows=" << rows << " width=" << width
              << " dim=" << dim << " pass=" << pass << " checked=" << count << '\n';
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string(argv[2]) == "gemma"),
            "pass isolated device index and optional gemma");
    auto device = select_device(std::stoi(argv[1]));
    for (size_t width : {344, 4095, 4096, 4097}) exercise(device, 2, 37, width, -1);
    if (argc == 3) exercise(device, 16, 4096, 4096, 3);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
