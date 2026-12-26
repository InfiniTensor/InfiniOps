#include <infini/ops/contracts/sum.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
constexpr float guard = -37.f;

void check(const Context &first, const Context &second, std::size_t rows,
           std::size_t width, bool batched, bool keep) {
  const auto f = DataType::kFloat32;
  const auto xs = batched ? Tensor::Shape{1, rows, width} : Tensor::Shape{rows, width};
  auto ys = batched ? Tensor::Shape{1, rows} : Tensor::Shape{rows};
  if (keep) ys.push_back(1);
  const contracts::Sum::Attrs attrs{
      std::vector<std::int64_t>{keep ? static_cast<std::int64_t>(xs.size()) - 1 : -1}, keep};
  std::vector<float> data(rows * width + 8, guard), initial(rows + 8, guard);
  Buffer a(data), b(initial), c(data), d(initial), snapshot(initial);
  const Tensor x(static_cast<float *>(a.data.get()) + 4, xs, f, first.device);
  const Tensor y(static_cast<float *>(b.data.get()) + 4, ys, f, first.device);
  auto plan = functional::prepare_sum(first, x, y, attrs);
  require(plan.provider_id() == std::string("hygon.dtk.sum_axis:") + contracts::Sum::hash,
          "unexpected text row provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected Sum workspace");
  for (auto offset : {4, 5}) {
    const Tensor alias(static_cast<float *>(a.data.get()) + offset, ys, f, first.device);
    require(!sdk::global_registry().can_prepare<contracts::Sum>(first, {x, alias}, attrs),
            "accepted overlapping storage");
    require(!plan.run_if_supported(second, {x, alias}, attrs), "accepted aliased rebind");
  }
  require(!plan.run_if_supported(second, {x, y}, {attrs.dim, !keep}), "accepted changed attributes");

  std::mt19937 gen(143);
  for (unsigned pass = 0; pass < 2; ++pass) {
    const auto &ctx = pass ? second : first;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const unsigned offset = pass ? 1 : 4;
    auto &input = pass ? c : a;
    auto &output = pass ? d : b;
    const Tensor live_x(static_cast<float *>(input.data.get()) + offset, xs, f, ctx.device);
    const Tensor live_y(static_cast<float *>(output.data.get()) + offset, ys, f, ctx.device);
    std::fill(data.begin(), data.end(), guard);
    auto expected = initial;
    for (std::size_t r = 0; r < rows; ++r) {
      auto *row = data.data() + offset + r * width;
      std::fill_n(row, width, 0.f);
      if (r < 6) {
        // Cancellation at three possible staging boundaries.
        const unsigned k = 256u << (r / 2);
        row[k - 2] = 0x1p26f;
        row[k - 1] = r % 2 ? 1.f : -0x1p26f;
        row[k] = r % 2 ? -0x1p26f : 1.f;
      } else if (r < 8) {
        row[0] = 1;
        row[width - 1] = r == 6 ? 0x1p-24f : 0x1.8p-23f;
      } else if (r == 8) {
        std::fill_n(row, width, -0.f);
      } else if (r == 9) {
        row[0] = std::numeric_limits<float>::infinity();
        row[width - 1] = -row[0];
      } else if (r == 10) {
        row[0] = row[width - 1] = 0x1p127f;
      } else if (r == 11) {
        row[width - 1] = std::numeric_limits<float>::denorm_min();
      } else if (r == 12) {
        row[width - 1] = std::numeric_limits<float>::quiet_NaN();
      } else if (r == 13) {
        row[0] = -std::numeric_limits<float>::infinity();
      } else {
        for (std::size_t j = 0; j < width; ++j)
          row[j] = std::ldexp(float(int(gen() % 65537) - 32768), -int(j % 21) - 6);
      }
      float sum = 0;
      for (std::size_t j = 0; j < width; ++j) sum += row[j];
      expected[offset + r] = sum;
    }
    require(expected[offset] == 1 && expected[offset + 1] == 0, "host reassociated additions");
    checked(cudaMemcpyAsync(input.data.get(), data.data(), input.bytes(), cudaMemcpyHostToDevice, stream));
    plan.run(ctx, {live_x, live_y});
    // Observe the result on the supplied nonblocking stream before any blocking transfer.
    checked(cudaMemcpyAsync(snapshot.data.get(), output.data.get(), output.bytes(),
                            cudaMemcpyDeviceToDevice, stream));
    checked(cudaStreamSynchronize(stream));
    for (const auto &result : {snapshot.read(), output.read()}) {
      for (std::size_t i = 0; i < result.size(); ++i) {
        if (std::isnan(expected[i]) && std::isnan(result[i])) continue;
        require(std::memcmp(&expected[i], &result[i], sizeof(float)) == 0, "row or guard mismatch");
      }
    }
    require(std::memcmp(input.read().data(), data.data(), input.bytes()) == 0, "input changed");
  }
  std::cout << "PASS " << rows << ' ' << width << ' ' << batched << ' ' << keep << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_sum_text_rows ORDINAL");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, ordinal)), second(first);
    first.stream = a.handle;
    second.stream = b.handle;
    for (bool batched : {false, true}) {
      for (auto n : {255, 256, 316, 384, 385, 512, 513, 716, 1024, 1025})
        check(first, second, n, 4096, batched, n % 2 == 0);
      for (auto n : {95, 96, 119, 224, 225, 355, 384, 385, 512, 513})
        check(first, second, n, 5120, batched, n % 2 == 0);
      for (auto w : {4095, 4097, 5119, 5121})
        check(first, second, 303, w, batched, true);
    }
    for (bool keep : {false, true}) {
      check(first, second, 330, 4096, true, keep);
      check(first, second, 220, 5120, false, keep);
    }
    std::cout << "HYGON_SUM_TEXT_ROWS_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
