#include <infini/ops/testing/cpu_tensor_cases.h>
#include <limits>
#include <stdexcept>
#include <string>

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

void expect_failure(const TensorCase &entry, const std::string &prefix) {
  try {
    run_cpu_tensor_cases({entry}, [](const auto &) {});
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()).find(prefix) == 0)
      return;
    throw;
  }
  throw std::runtime_error("expected tensor-case rejection");
}

void relative_error(DataType dtype) {
  TensorCase entry;
  entry.dtype = dtype;
  entry.shape = {2};
  entry.absolute_tolerance = 0x1p-10f;
  const auto check = [&](auto &initial, auto &expected) {
    // At -1024, the absolute and relative contributions are both 2^-10.
    // The second element has zero reference and gets no relative allowance.
    initial = {-1024 + 0x1p-9f, 0x1p-10f};
    expected = {-1024, 0};
    expect_failure(entry, "independent tensor-case golden mismatch at element 0");
    entry.relative_tolerance = 0;
    expect_failure(entry, "independent tensor-case golden mismatch at element 0");
    entry.relative_tolerance = 0x1p-20f;
    run_cpu_tensor_cases({entry}, [](const auto &) {});
    initial[1] = 0x1p-9f;
    expect_failure(entry, "independent tensor-case golden mismatch at element 1");
    for (float bad : {-1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
      entry.relative_tolerance = bad;
      expect_failure(entry, "invalid tensor-case golden or tolerance");
    }
  };
  if (dtype == DataType::kFloat64)
    check(entry.double_initial, entry.double_expected);
  else
    check(entry.initial, entry.expected);
}

int main() {
  relative_error(DataType::kFloat32);
  relative_error(DataType::kFloat64);
  TensorCase integer;
  integer.dtype = DataType::kInt32;
  integer.shape = {1};
  integer.initial = integer.expected = {1};
  integer.relative_tolerance = 1e-6f;
  expect_failure(integer, "invalid tensor-case golden or tolerance");
  roundtrip<std::int8_t>(DataType::kInt8);
  roundtrip<std::int16_t>(DataType::kInt16);
  roundtrip<std::int32_t>(DataType::kInt32);
  roundtrip<std::int64_t>(DataType::kInt64);
  roundtrip<std::uint8_t>(DataType::kUInt8);
  roundtrip<std::uint16_t>(DataType::kUInt16);
  roundtrip<std::uint32_t>(DataType::kUInt32);
  roundtrip<std::uint64_t>(DataType::kUInt64);
}
