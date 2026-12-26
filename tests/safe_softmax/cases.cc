#include "rows.h"
#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/testing/runner.h>

#include <array>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using Op = contracts::SafeSoftmax;
using namespace infini::ops::testing;

void exercise(const sdk::Registry &registry, Session &session, const RunnerOptions &options,
              std::size_t rows, std::size_t width) {
  // Keep a single repeated tile on the host, even for 1 GiB tensors.
  const std::size_t tile = std::min<std::size_t>(rows, 512);
  if (!tile || tile % 8 || rows % tile || width < 4) throw std::logic_error("invalid fixture shape");
  const auto count = rows * width;
  const auto bytes = tile * width * sizeof(float);
  using Guard = std::array<unsigned char, 256>;
  Guard pattern{}, fence{};
  pattern.fill(0xa5);
  auto allocate = [&] { return session.allocate(count * sizeof(float) + 2 * pattern.size()); };
  auto input = allocate(), output = allocate();
  auto x = static_cast<float *>(input.get()) + pattern.size() / sizeof(float);
  auto y = static_cast<float *>(output.get()) + pattern.size() / sizeof(float);
  Op::Args args{Tensor(x, {rows, width}, DataType::kFloat32, session.device()),
                Tensor(y, {rows, width}, DataType::kFloat32, session.device())};
  std::vector<float> reference(tile * width), result(tile * width, -37.f);
  safe_rows::fill(reference.data(), tile, width);
  const std::array<void *, 4> guards{input.get(), x + count, output.get(), y + count};
  try {
    if (!options.contracts_only) {
      if (!options.explicit_provider || options.provider.empty())
        throw std::invalid_argument("specify an explicit SafeSoftmax provider");
      if (session.device().type() != Device::Type::kCpu && !session.stream())
        throw std::invalid_argument("SafeSoftmax needs an explicit device stream");
      for (auto ptr : guards) session.upload(ptr, pattern.data(), pattern.size());
      for (std::size_t offset = 0; offset < count; offset += reference.size()) {
        session.upload(x + offset, reference.data(), bytes);
        session.upload(y + offset, result.data(), bytes);
      }
      session.synchronize();
    }
    run_contract_case<Op>(registry, session, options, args, {-1},
                          [](const Context &) { throw std::logic_error("unexpected fallback"); });
    session.synchronize();
    for (auto ptr : guards) {
      session.download(fence.data(), ptr, fence.size());
      session.synchronize();
      if (pattern != fence) throw std::runtime_error("SafeSoftmax guard overwritten");
    }
    for (std::size_t offset = 0; offset < count; offset += reference.size()) {
      session.download(result.data(), x + offset, bytes);
      session.synchronize();
      if (std::memcmp(reference.data(), result.data(), bytes))
        throw std::runtime_error("SafeSoftmax modified its input");
      session.download(result.data(), y + offset, bytes);
      session.synchronize();
      for (std::size_t i = 0; i < result.size(); ++i) {
        const auto row = (i + offset) / width, col = i % width;
        if (!safe_rows::matches(result[i], row, col, width)) {
          std::ostringstream reason;
          reason << "SafeSoftmax mismatch row=" << row << " col=" << col << " value=" << result[i];
          throw std::runtime_error(reason.str());
        }
      }
    }
  } catch (...) {
    // Complete outstanding work before the tile or device storage is freed.
    try { session.synchronize(); } catch (...) { std::terminate(); }
    throw;
  }
}
} // namespace

void add_safe_softmax_cases(std::vector<infini::ops::testing::SuiteCase> &cases) {
  auto add = [&](std::size_t rows, std::size_t width, const char *hash) {
    const auto name = std::string(Op::key) + "/ieee_" + std::to_string(rows) + "x" + std::to_string(width);
    cases.push_back({name, "tensor_cases",
                     [=](const auto &registry, auto &session, const auto &options) {
                       exercise(registry, session, options, rows, width);
                     },
                     "session", hash,
                     [](const sdk::Registry &registry, Device::Type device) {
                       return registry.provider_ids<Op>(device);
                     },
                     false, Op::key, false, false, true});
  };
  add(8, 4, SMALL_HASH);
  add(1024, 4096, TILED_HASH);
  add(32768, 4096, MEDIUM_HASH);
  add(65536, 4096, LARGE_HASH);
}
