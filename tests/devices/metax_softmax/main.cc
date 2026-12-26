#include <infini/ops/contracts/softmax.h>
#include <infini/ops/contracts/softmax_backward.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Forward = contracts::Softmax;
using Backward = contracts::SoftmaxBackward;

// Store the high 16 bits after round-to-nearest-even, independently of MACA.
struct BF16 {
  std::uint16_t bits;
  explicit BF16(float value) {
    std::uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    bits = std::isnan(value) ? 0x7fc0 : (word + 0x7fff + ((word >> 16) & 1)) >> 16;
  }
  operator float() const {
    std::uint32_t word = std::uint32_t(bits) << 16;
    float result;
    std::memcpy(&result, &word, sizeof(word));
    return result;
  }
};

template<class T>
struct Storage {
  std::vector<T> values;
  std::unique_ptr<void, decltype(&mcFree)> data{nullptr, mcFree};
  explicit Storage(std::size_t count) : values(count + 2, T(-37.f)) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    data.reset(p);
  }
  std::size_t bytes() const { return values.size() * sizeof(T); }
  void upload() { check(mcMemcpy(data.get(), values.data(), bytes(), mcMemcpyHostToDevice)); }
  void download() {
    check(mcMemcpy(values.data(), data.get(), bytes(), mcMemcpyDeviceToHost));
    require(values.front() == -37.f && values.back() == -37.f, "guard overwritten");
  }
  T *start() { return static_cast<T *>(data.get()) + 1; }
};

template<class T>
void compare(float actual, double expected, const char *op, std::size_t i) {
  if (std::isnan(expected) && std::isnan(actual)) return;
  const double tolerance = sizeof(T) == 2 ? 0.004 * std::abs(expected) + 2e-9
                                         : 3e-6 * std::abs(expected) + 2e-8;
  if (!(std::abs(actual - expected) <= tolerance))
    throw std::runtime_error(std::string(op) + " mismatch at " + std::to_string(i) +
                             " got " + std::to_string(actual) + " expected " + std::to_string(expected));
}

template<class T>
void run_case(const sdk::Registry &registry, const Context &prepare, const Context &run,
              std::size_t width, bool padded) {
  constexpr std::size_t rows = 11;
  const std::size_t pitch = width + padded;
  const auto type = sizeof(T) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  Storage<T> x(rows * pitch), y(rows * width), dy(rows * width), dx(rows * width), unused(rows * width);
  const auto view = [&](Storage<T> &s) {
    return Tensor(s.start(), {rows, width}, type, run.device);
  };
  const Tensor input(x.start(), {rows, width}, type, run.device,
                     {static_cast<Tensor::Stride>(pitch), 1});
  const auto output = view(y), grad = view(dy), result = view(dx), dummy = view(unused);
  const float inf = std::numeric_limits<float>::infinity();
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t j = 0; j < width; ++j) {
      float v = (int((j * 757 + r * 31) % 259) - 129) / 16.f;
      if (r == 0) v = 0.f;
      if (r == 1 && j % 3) v = -inf;
      if (r == 2) v = j == width - 1 ? 1.e30f : -1.e30f;
      if (r == 3) v = j < 2 ? 1.e30f : -inf;
      if (r == 4) v = -1.e30f;
      if (width == 4096 && !padded) {
        if (r == 5) v = -inf;
        if (r == 6 && j == 65) v = inf;
        if (r == 7 && j == 4095) v = std::numeric_limits<float>::quiet_NaN();
      }
      x.values[1 + r * pitch + j] = T(v);
      dy.values[1 + r * width + j] = T((int((j * 13 + r) % 37) - 18) / 8.f);
    }
  }
  for (auto *s : {&x, &y, &dy, &dx, &unused}) s->upload();

  // Prepare on another stream and replace all dense addresses. The backward
  // call must consume the newly produced probabilities on the run stream.
  const Forward::Args fa{padded ? input : grad, dummy};
  const Backward::Args ba{output, grad, dummy};
  const Policy fp{std::string("metax.maca.softmax.rows:") + Forward::hash};
  const Policy bp{std::string("metax.maca.softmax_backward.rows:") + Backward::hash};
  const bool long_row = width == 4096 && !padded;
  const bool direct = width == 4096 || (width >= 256 && width <= 1025);
  require(bool(registry.can_prepare<Forward>(prepare, fa, {-1}, fp)) == long_row, "forward scope");
  require(bool(registry.can_prepare<Backward>(prepare, ba, {1}, bp)) == direct, "backward scope");
  auto f = registry.prepare<Forward>(prepare, fa, {-1}, long_row ? fp : Policy{});
  auto b = registry.prepare<Backward>(prepare, ba, {1}, direct ? bp : Policy{});
  require(!f.workspace_size_in_bytes() && !b.workspace_size_in_bytes(), "unexpected workspace");
  require(!f.run_if_supported(run, {output, output}, {-1}), "accepted aliased output");
  require(!b.run_if_supported(run, {grad, output, grad}, {1}) &&
          !b.run_if_supported(run, {grad, output, output}, {1}), "accepted aliased gradient");
  if (padded) {
    require(!b.run_if_supported(run, {input, output, result}, {1}), "changed stride accepted");
    require(!registry.can_prepare<Backward>(run, {input, output, result}, {-1}, Policy{b.provider_id()}),
            "dense backward accepted a padded gradient");
  } else {
    const Tensor overlap(x.start() + 1, {rows, width}, type, run.device);
    require(!f.run_if_supported(run, {input, overlap}, {-1}), "accepted partial overlap");
    require(!b.run_if_supported(run, {grad, input, overlap}, {1}), "accepted partial grad overlap");
  }
  check(mcDeviceSynchronize());
  f.run(run, {input, output});
  b.run(run, {grad, output, result});
  check(mcStreamSynchronize(static_cast<mcStream_t>(run.stream)));
  y.download();
  dx.download();
  unused.download();
  for (T v : unused.values) require(v == -37.f, "preparation buffer modified");

  for (std::size_t r = 0; r < rows; ++r) {
    const auto *logits = x.values.data() + 1 + r * pitch;
    const auto base = 1 + r * width;
    double peak = -inf, sum = 0., dot = 0.;
    for (std::size_t j = 0; j < width; ++j) peak = std::max(peak, double(logits[j]));
    for (std::size_t j = 0; j < width; ++j) {
      sum += std::exp(double(logits[j]) - peak);
      dot += double(y.values[base + j]) * double(dy.values[base + j]);
    }
    for (std::size_t j = 0; j < width; ++j) {
      const auto i = base + j;
      const double expected = std::exp(double(logits[j]) - peak) / sum;
      compare<T>(y.values[i], expected, "softmax", i);
      compare<T>(dx.values[i], double(y.values[i]) * (double(dy.values[i]) - dot), "backward", i);
      if (expected == 0.) require(y.values[i] == 0.f, "masked probability nonzero");
    }
  }
}
} // namespace

int main() {
  try {
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "expose exactly one MACA device");
    infini::rt::set_runtime_device_type(Device::Type::kMetax);
    check(mcSetDevice(0));
    Stream first, second;
    Context a(Device(Device::Type::kMetax, 0)), b(a.device);
    a.stream = first.value;
    b.stream = second.value;
    const auto &registry = sdk::global_registry();
    for (unsigned width : {4096, 4095, 4097}) {
      run_case<float>(registry, a, b, width, false);
      run_case<BF16>(registry, a, b, width, false);
    }
    run_case<float>(registry, a, b, 4096, true);
    run_case<BF16>(registry, a, b, 4096, true);
    const Tensor empty(nullptr, {0, 4096}, DataType::kFloat32, a.device);
    require(!registry.can_prepare<Forward>(a, {empty, empty}, {2}), "invalid empty axis");
    require(!registry.can_prepare<Backward>(a, {empty, empty, empty}, {-3}), "invalid negative axis");
    auto default_f = registry.prepare<Forward>(a, {empty, empty}, {-1});
    require(default_f.provider_id() == std::string("pilot.metax.softmax.0:") + Forward::hash, "default forward");
    default_f.run(b, {empty, empty});
    registry.prepare<Backward>(a, {empty, empty, empty}, {-1}).run(b, {empty, empty, empty});
    std::cout << "PASS MetaX Softmax and SoftmaxBackward\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
