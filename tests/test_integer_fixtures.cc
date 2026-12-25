#include <infini/ops/testing/cpu_tensor_cases.h>
#include <limits>
#include <stdexcept>

using namespace infini::ops;
using namespace infini::ops::testing;

template <class Int> void roundtrip(DataType dtype) {
  constexpr auto hi = std::numeric_limits<Int>::max();
  constexpr auto lo = std::numeric_limits<Int>::min();
  TensorCase entry;
  entry.shape = {2};
  entry.dtype = dtype;
  if constexpr (std::is_unsigned_v<Int>) {
    entry.unsigned_initial = integer_values<std::uint64_t>(2, lo, {{1, hi}});
    entry.unsigned_expected = {lo, hi};
  } else {
    entry.integer_initial = integer_values(2, lo, {{1, hi}});
    entry.integer_expected = {lo, hi};
  }
  run_cpu_tensor_cases({entry}, [&](const auto &args) {
    const auto *data = static_cast<const Int *>(args[0]->data());
    if (data[0] != lo || data[1] != hi)
      throw std::runtime_error("integer fixture lost precision");
  });
  if constexpr (std::is_unsigned_v<Int>)
    --entry.unsigned_expected[1];
  else
    --entry.integer_expected[1];
  try {
    run_cpu_tensor_cases({entry}, [](const auto &) {});
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()) == "independent tensor-case golden mismatch at element 1")
      return;
    throw;
  }
  throw std::runtime_error("integer fixture accepted off-by-one");
}

int main() {
  roundtrip<std::int8_t>(DataType::kInt8);
  roundtrip<std::int16_t>(DataType::kInt16);
  roundtrip<std::int32_t>(DataType::kInt32);
  roundtrip<std::int64_t>(DataType::kInt64);
  roundtrip<std::uint8_t>(DataType::kUInt8);
  roundtrip<std::uint16_t>(DataType::kUInt16);
  roundtrip<std::uint32_t>(DataType::kUInt32);
  roundtrip<std::uint64_t>(DataType::kUInt64);
}
