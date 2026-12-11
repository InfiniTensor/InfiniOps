#include <infini/ops/build_config.h>
#include <infini/ops/contracts/silu_and_mul.h>
#include <infini/ops/testing/unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class T>
std::vector<T> pack(const std::vector<float> &values) {
  std::vector<T> result;
  result.reserve(values.size());
  for (float value : values) {
    if constexpr (std::is_floating_point_v<T>)
      result.push_back(static_cast<T>(value));
    else
      result.push_back(T::FromFloat(value));
  }
  return result;
}

template <class T>
bool equal_bits(const std::vector<T> &a, const std::vector<T> &b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <class T>
void check_values(const std::vector<T> &values, const testing::UnaryCase &fixture) {
  require(values.size() == fixture.expected.size(), "different output cardinality");
  for (std::size_t i = 0; i < values.size(); ++i) {
    double observed;
    if constexpr (std::is_floating_point_v<T>)
      observed = values[i];
    else
      observed = values[i].ToFloat();
    const auto expected = fixture.expected[i];
    const double atol = std::is_floating_point_v<T> ? 1e-6 : 0.006 * std::abs(expected);
    require(std::isfinite(observed) && std::abs(observed - expected) <= atol,
            "public packed SiLU expected value differs");
    if (expected == fixture.initial[i])
      require(observed == expected, "output guard changed");
  }
}

template <class T, DataType dtype>
void run_typed(const Context &context, const testing::UnaryCase &fixture) {
  const auto original = pack<T>(fixture.input);
  const auto fill = pack<T>(fixture.initial);
  auto input = original, output = fill, rebound = fill;
  const auto out_strides = testing::suite_strides(fixture.output_shape, fixture.output_strides);
  const Tensor x(input.data(), fixture.input_shape, dtype, context.device,
                 testing::suite_strides(fixture.input_shape, fixture.input_strides));
  const Tensor y(output.data(), fixture.output_shape, dtype, context.device, out_strides);
  const Tensor z(rebound.data(), fixture.output_shape, dtype, context.device, out_strides);
  auto plan = functional::prepare_silu_and_mul(context, x, y);
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "CPU packed SiLU prepared capabilities changed");
  plan.call(context, {x, y});
  plan.call(context, {x, z});
  require(equal_bits(output, rebound), "modern SiLU address rebind differs");
  require(equal_bits(input, original), "modern SiLU input changed");
  check_values(output, fixture);
  if (y.numel()) {
    const Tensor aliased(input.data(), fixture.output_shape, dtype, context.device, out_strides);
    require(!functional::can_prepare_silu_and_mul(context, {x, aliased}),
            "modern SiLU accepted overlapping input and output");
  }
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = SiluAndMul::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && SiluAndMul::CanMake(config, x, y),
          "legacy packed SiLU default or CanMake changed");
  Handle handle;
  std::copy(fill.begin(), fill.end(), rebound.begin());
  SiluAndMul::Call(handle, config, x, z);
  require(equal_bits(rebound, output), "legacy SiLU immediate call differs");
  auto legacy = SiluAndMul::Make(config, x, y);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy packed SiLU prepared capabilities changed");
  std::copy(fill.begin(), fill.end(), rebound.begin());
  (*legacy)(handle, x, z);
  require(equal_bits(rebound, output), "legacy SiLU prepared execution differs");
  require(equal_bits(input, original), "legacy SiLU input changed");
#endif
  std::cout << "BITS " << static_cast<int>(dtype);
  const auto *bytes = reinterpret_cast<const unsigned char *>(output.data());
  for (std::size_t i = 0; i < output.size() * sizeof(T); ++i)
    std::cout << ' ' << std::hex << std::setw(2) << std::setfill('0') << unsigned(bytes[i]);
  std::cout << std::dec << '\n';
}

void run_case(const Context &context, const testing::UnaryCase &fixture) {
  run_typed<float, DataType::kFloat32>(context, fixture);
  run_typed<double, DataType::kFloat64>(context, fixture);
  run_typed<infini::rt::Float16, DataType::kFloat16>(context, fixture);
  run_typed<infini::rt::BFloat16, DataType::kBFloat16>(context, fixture);
}

void print_loaded_library() {
#ifdef _WIN32
  HMODULE mod = nullptr;
  require(GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(&sdk::global_registry), &mod),
          "Cannot identify the loaded InfiniOps DLL");
  char path[MAX_PATH];
  const auto length = GetModuleFileNameA(mod, path, sizeof(path));
  require(length && length < sizeof(path), "Cannot read InfiniOps DLL path");
  std::cout << "LOADED " << path << '\n';
#else
  Dl_info info{};
  require(dladdr(reinterpret_cast<void *>(&sdk::global_registry), &info),
          "Cannot identify loaded InfiniOps library");
  std::cout << "LOADED " << info.dli_fname << '\n';
#endif
}
} // namespace

int main() {
  try {
    constexpr auto cpu = Device::Type::kCpu;
    const auto providers = sdk::global_registry().provider_ids<Contract>(cpu);
    require(providers.size() == 1, "expected one CPU packed SiLU provider");
#if INFINIOPS_ENABLE_LM_COMPAT
    require(SiluAndMul::active_implementation_indices(cpu) == std::vector<std::size_t>{0},
            "legacy SiLU slot list changed");
    require(providers.front() == std::string("lm.native.cpu.silu_and_mul.0:") + Contract::hash,
            "fixed LM CPU modern provider ID changed");
#endif
    std::cout << "PROVIDER " << providers.front() << '\n';
    print_loaded_library();
    const Context context{Device(cpu, 0)};
#include "cases.inc"
    std::cout << "CPU_PACKED_SILU_PASSED\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
