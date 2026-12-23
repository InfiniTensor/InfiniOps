#include <infini/ops/build_config.h>
#include <infini/ops/contracts/row_l2_normalize.h>
#include <infini/rt/cpu/data_type_.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <type_traits>

namespace {
using namespace infini::ops;
using Contract = contracts::RowL2Normalize;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class Invoke> void require_rejected(Invoke invoke, std::string_view expected) {
  try {
    invoke();
  } catch (const std::invalid_argument &error) {
    require(std::string_view(error.what()).find(expected) != std::string_view::npos,
            "wrong input rejection");
    return;
  }
  throw std::runtime_error("input unexpectedly accepted");
}

template <class T> T pack(float value) {
  if constexpr (std::is_same_v<T, float>)
    return value;
  else
    return T::FromFloat(value);
}

template <class T> float unpack(T value) {
  if constexpr (std::is_same_v<T, float>)
    return value;
  else
    return value.ToFloat();
}

template <class T> bool same_bits(const std::vector<T> &a, const std::vector<T> &b) {
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <class T, DataType dtype> void check_type(const Context &context) {
  constexpr std::size_t cols = 65;
  const auto guard = pack<T>(-37);
  std::vector<T> input(3 * cols + 1, guard);
  for (std::size_t i = 0; i < cols; ++i) {
    input[i] = pack<T>(static_cast<float>(static_cast<int>(i % 17) - 8) / 17.0f);
    input[cols + i] = pack<T>(0);
    input[2 * cols + i] = pack<T>(1);
  }
  input[2 * cols + 19] = pack<T>(std::numeric_limits<float>::quiet_NaN());
  const auto source = input;
  std::vector<T> expected(input.size(), guard), actual = expected, aliased = input;
  const auto view = [&](T *p) { return Tensor(p, {3, cols}, dtype, context.device); };
  const auto x = view(input.data()), y = view(expected.data()), z = view(actual.data());
  const auto alias = view(aliased.data()), overlap = view(input.data() + 1);
  require(!functional::can_prepare_row_l2_normalize(context, {x, overlap}),
          "modern RowL2Normalize accepted a partial overlap");
  require(!functional::can_prepare_row_l2_normalize(context, {x, y}, {-0.01}),
          "modern RowL2Normalize accepted a negative epsilon");

  auto plan = functional::prepare_row_l2_normalize(context, x, y);
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "CPU RowL2Normalize capabilities changed");
  plan.call(context, {x, y});
  plan.call(context, {x, z});
  require(same_bits(expected, actual), "different rebound output");
  plan.call(context, {alias, alias});
  require(same_bits(expected, aliased), "different in-place output");
  require(std::isfinite(unpack(expected[0])) && std::isnan(unpack(expected[cols])) &&
              std::isnan(unpack(expected[2 * cols])) && unpack(expected.back()) == -37,
          "wrong finite, NaN or guard result");

#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = RowL2Normalize::DefaultConfig(context.device.type());
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              RowL2Normalize::CanMake(config, x, 0.0, y) &&
              !RowL2Normalize::CanMake(config, x, 0.0, overlap),
          "legacy RowL2Normalize support or automatic slot changed");
  const Handle handle;
  std::fill(actual.begin(), actual.end(), guard);
  RowL2Normalize::Call(handle, config, x, 0.0, z);
  require(same_bits(expected, actual), "legacy Call differs");
  auto op = RowL2Normalize::Make(config, x, 0.0, y);
  require(!op->capture_safe() && op->workspace_size_in_bytes() == 0,
          "legacy RowL2Normalize capabilities changed");
  std::fill(actual.begin(), actual.end(), guard);
  (*op)(handle, x, 0.0, z);
  require(same_bits(expected, actual), "legacy Make output differs");
  require_rejected([&] { (*op)(handle, x, -0.0, z); }, "metadata or eps changed");
  require_rejected([&] { (*op)(handle, x, 0.0, overlap); }, "pointer or alias changed");
#endif
  require(same_bits(source, input), "read-only data changed");
  std::cout << "BITS " << static_cast<int>(dtype);
  const auto *bytes = reinterpret_cast<const unsigned char *>(expected.data());
  for (std::size_t i = 0; i < expected.size() * sizeof(T); ++i)
    std::cout << ' ' << std::hex << std::setw(2) << std::setfill('0') << unsigned(bytes[i]);
  std::cout << std::dec << '\n';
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
          "Cannot identify the loaded InfiniOps library");
  std::cout << "LOADED " << info.dli_fname << '\n';
#endif
}
} // namespace

int main() {
  try {
    constexpr auto cpu = Device::Type::kCpu;
    const auto providers = sdk::global_registry().provider_ids<Contract>(cpu);
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.cpu.row_l2_normalize.0:") + Contract::hash;
    require(RowL2Normalize::active_implementation_indices(cpu) == std::vector<std::size_t>{0},
            "legacy RowL2Normalize slot list changed");
#else
    const std::string id = "cpu.native.row_l2_normalize";
#endif
    require(providers == std::vector<std::string>{id}, "wrong RowL2Normalize provider ID");
    std::cout << "PROVIDER " << id << '\n';
    print_loaded_library();
    const Context context{Device(cpu, 0)};
    check_type<float, DataType::kFloat32>(context);
    check_type<infini::rt::Float16, DataType::kFloat16>(context);
    check_type<infini::rt::BFloat16, DataType::kBFloat16>(context);
    std::cout << "CPU_ROW_L2_PROTOCOLS_PASSED\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
