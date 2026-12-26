// Exercise the safe composition separately from the ordinary Softmax contract.
#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/clamp_scalar.h>
#include <infini/ops/contracts/is_inf.h>
#include <infini/ops/contracts/masked_fill_scalar.h>
#include <infini/ops/contracts/max_dim.h>
#include <infini/ops/contracts/softmax.h>
#include <infini/ops/contracts/softmax_backward.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();
constexpr auto fp32 = DataType::kFloat32;

void same(const std::vector<float> &a, const std::vector<float> &b, const char *label) {
  require(a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), label);
}

float score(unsigned row, unsigned col, unsigned width) {
  switch (row % 13) {
    case 0: case 1: return -inf;
    case 2: return col == 0 ? nan_value : -inf;
    case 3: return col + 1 == width ? nan_value : -inf;
    case 4: return col == width / 2 ? inf : -inf;
    case 5: return col + 1 == width ? -3.e38f : -inf;
    case 6: return col % 2 ? -0.f : 0.f;
    case 7: return col == 0 ? 0.f : -inf;
    case 8: return col % 2 ? 3.e38f : -3.e38f;
    case 9: return -3.e38f;
    default:
      if (row % 13 == 10 && col > row % width) return -inf;
      return (int((row * 71 + col * 137) % 1019) - 509) / 64.f;
  }
}

// Keep both normalization and the gradient dot product at their original
// shape. Only the independent row predicates use bounded batches.
void exercise(Device device, unsigned rows, unsigned width, unsigned tile, unsigned seed) {
  Stream first, second;
  Context c(device);
  c.stream = first.value;
  const unsigned span = rows * width, shift = span + 33;
  std::vector<float> input(shift + span + 32, 17.f), grad = input;
  std::vector<uint8_t> expected_mask(rows * 2, 1);
  for (unsigned pass = 0; pass < 2; ++pass) {
    for (unsigned r = 0; r < rows; ++r) {
      const auto key = seed + r + pass * rows;
      for (unsigned j = 0; j < width; ++j) {
        const auto i = pass * shift + r * width + j;
        input[i] = score(key, j, width);
        if (input[i] != -inf) expected_mask[pass * rows + r] = 0;
        grad[i] = (int((key * 17 + j * 11) % 31) - 15) / 16.f;
        if (key % 13 == 1 && j == width - 1) grad[i] = inf;
      }
    }
  }
  std::vector<float> initial(input.size(), 23.f);
  Buffer<float> x(first.value, input), dy(first.value, grad), y(first.value, initial),
      dx(first.value, initial), ref_y(first.value, initial), ref_dx(first.value, initial);
  Buffer<uint8_t> direct(first.value, expected_mask), mask(first.value, std::vector<uint8_t>(rows, 2));
  Buffer<float> maxima(first.value, std::vector<float>(rows)), clipped(first.value, std::vector<float>(rows));
  Buffer<int64_t> indices(first.value, std::vector<int64_t>(rows));
  auto view = [&](const auto &buffer, unsigned start, unsigned n, unsigned w, DataType type) {
    const auto base = buffer.view(device, {n, w}, type);
    return Tensor(static_cast<char *>(const_cast<void *>(base.data())) + start * base.element_size(),
                  {n, w}, type, device);
  };
  auto data = [&](const auto &b, unsigned offset) { return view(b, offset, rows, width, fp32); };
  const auto a = data(x, 0), b = data(y, 0), g = data(dy, 0);
  auto forward = functional::prepare_softmax(c, a, b, {-1});
  auto backward = functional::prepare_softmax_backward(c, g, b, data(dx, 0), {1});
  require(forward.provider_id() == std::string("pilot.ascend.softmax.0:") + contracts::Softmax::hash &&
          backward.provider_id() == std::string("ascend.aclnn.softmax_backward:") + contracts::SoftmaxBackward::hash,
          "expected native FP32 defaults");
  require(!forward.run_if_supported(c, {a, a}, {-1}) &&
          !forward.run_if_supported(c, {a, data(x, 1)}, {-1}) &&
          !backward.run_if_supported(c, {g, b, b}, {1}) &&
          !backward.run_if_supported(c, {g, b, data(dy, 1)}, {1}), "accepted overlapping bindings");

  const auto m = mask.view(device, {rows, 1}, DataType::kBool);
  const auto hi = maxima.view(device, {rows, 1}, fp32), clip = clipped.view(device, {rows, 1}, fp32);
  auto fill = functional::prepare_masked_fill_scalar(c, b, m, b, {0.});
  auto clamp = functional::prepare_clamp_scalar(c, hi, clip, {-inf, 0.});
  auto is_inf = functional::prepare_is_inf(c, clip, m);
  auto reduce_args = [&](unsigned offset, unsigned r, unsigned n) -> contracts::MaxDim::Args {
    return {view(x, offset + r * width, n, width, fp32), view(maxima, r, n, 1, fp32),
            view(indices, r, n, 1, DataType::kInt64)};
  };
  auto reduce = functional::prepare_max_dim_args(c, reduce_args(0, 0, tile), {-1, true});
  const auto bytes = reduce.workspace_size_in_bytes();
  require(bytes <= size_t(tile) * width * 5, "row scratch grew beyond tile");
  Buffer<uint8_t> scratch(first.value, std::vector<uint8_t>(std::max<size_t>(bytes, 1)));
  auto workspace = scratch.view(device, {std::max<size_t>(bytes, 1)}, DataType::kBool);
  for (unsigned pass = 0; pass < 2; ++pass) {
    c.stream = pass ? second.value : first.value;
    const unsigned off = pass * shift;
    const auto scores = data(x, off), upstream = data(dy, off);
    const auto saved = data(y, off), reference = data(ref_y, off);
    forward.call(c, {scores, reference});
    fill.call(c, {reference, view(direct, pass * rows, rows, 1, DataType::kBool), reference});
    backward.call(c, {upstream, reference, data(ref_dx, off)});

    forward.call(c, {scores, saved});
    Context bounded = c;
    bounded.workspace = const_cast<void *>(workspace.data());
    bounded.workspace_size_in_bytes = bytes;
    for (unsigned r = 0; r < rows; r += tile) {
      const unsigned n = std::min(tile, rows - r);
      auto args = reduce_args(off, r, n);
      if (n == tile) reduce.call(bounded, args);
      else functional::max_dim_args(bounded, args, {-1, true});
    }
    clamp.call(c, {hi, clip});
    is_inf.call(c, {clip, m});
    fill.call(c, {saved, m, saved});
    backward.call(c, {upstream, saved, data(dx, off)});
    check(rt::StreamSynchronize(c.stream), "finish before switching streams");
    const auto actual = mask.read();
    require(std::equal(actual.begin(), actual.end(), expected_mask.begin() + pass * rows), "row mask");
  }
  same(x.read(), input, "scores modified");
  same(dy.read(), grad, "upstream modified");
  direct.compare(expected_mask);
  const auto probabilities = y.read(), gradients = dx.read();
  same(probabilities, ref_y.read(), "saved probabilities differ");
  same(gradients, ref_dx.read(), "saved-output gradients differ");
  // Independently check the mathematics even if both arms reused a stale
  // descriptor. Use the stored probabilities for the backward reference.
  auto close = [](double got, double ref) {
    return std::abs(got - ref) <= 2e-6 + 2e-5 * std::abs(ref);
  };
  std::vector<double> weights(width);
  for (unsigned pass = 0; pass < 2; ++pass) {
    const unsigned end = pass ? input.size() : shift;
    for (unsigned i = pass * shift + span; i < end; ++i)
      require(probabilities[i] == 23.f && gradients[i] == 23.f, "guard");
    for (unsigned r = 0; r < rows; ++r) {
      const auto start = pass * shift + r * width;
      const auto mode = (seed + r + pass * rows) % 13;
      double sum = 0., dot = 0.;
      if (mode > 4) {
        const auto *p = input.data() + start;
        const double maximum = *std::max_element(p, p + width);
        for (unsigned j = 0; j < width; ++j) {
          sum += (weights[j] = std::exp(p[j] - maximum));
          dot += double(probabilities[start + j]) * grad[start + j];
        }
      }
      for (unsigned j = 0; j < width; ++j) {
        const auto i = start + j;
        const auto prob = probabilities[i], delta = gradients[i];
        if (mode <= 1) {
          require(prob == 0.f && !std::signbit(prob), "masked probability");
          // Infinite upstream times zero contaminates the dot product.
          require(mode ? std::isnan(delta) : delta == 0.f, "masked gradient");
        } else if (mode <= 4) {
          require(std::isnan(prob) && std::isnan(delta), "lost NaN");
        } else {
          require(close(prob, weights[j] / sum), "probability reference");
          require(close(delta, prob * (grad[i] - dot)), "gradient reference");
        }
      }
    }
  }
  std::cout << "PASS rows=" << rows << " width=" << width << " tile=" << tile
            << " workspace=" << bytes << " checked=" << 2 * span << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string(argv[2]) == "gemma"),
            "pass isolated device index and optional gemma");
    auto device = select_device(std::stoi(argv[1]));
    if (argc == 3) {
      // Prepare the actual bindings without allocating six full-size tensors.
      Stream stream;
      Context c(device);
      c.stream = stream.value;
      Tensor t(nullptr, {1, 16, 4096, 4096}, fp32, device);
      auto fwd = functional::prepare_softmax(c, t, t, {-1});
      auto bwd = functional::prepare_softmax_backward(c, t, t, t, {3});
      std::cout << "metadata " << fwd.provider_id() << " " << bwd.provider_id() << '\n';
      // Stream all rows in disjoint batches. Each exercise checks two bindings.
      for (unsigned seed = 0; seed < 65536; seed += 1024)
        exercise(device, 512, 4096, 256, seed);
      return 0;
    }
    for (unsigned w : {63, 316, 330, 1025, 4095, 4096, 4097})
      exercise(device, 83, w, 32, 0);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
