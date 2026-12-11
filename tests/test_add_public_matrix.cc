// Identical public-API source for the fixed old SDK and an Add-adapter
// candidate. Deterministic correctness/protocol cases; no performance or
// full-domain claim.
#include <infini/ops.h>
#if __has_include(<infini/ops/contracts/add_v2.h>)
#include <infini/ops/contracts/add_v2.h>
#define INFINIOPS_TEST_ADD_V2
#endif
#ifdef INFINIOPS_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using Half = infini::rt::Float16;
using BFloat = infini::rt::BFloat16;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}
#ifdef INFINIOPS_TEST_CUDA
void checked(cudaError_t result, const char *operation) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
}
#endif

struct Environment {
  bool gpu;
  Device device;
  void *stream = nullptr;
  void *other_stream = nullptr;
  int cpu_stream = 1, cpu_other_stream = 2;
  explicit Environment(bool nvidia, int index)
      : gpu(nvidia),
        device(nvidia ? Device::Type::kNvidia : Device::Type::kCpu, index) {
    if (gpu) {
#ifdef INFINIOPS_TEST_CUDA
      checked(cudaSetDevice(index), "select CUDA device");
      cudaStream_t first{}, second{};
      checked(cudaStreamCreateWithFlags(&first, cudaStreamNonBlocking),
              "create stream");
      stream = first;
      checked(cudaStreamCreateWithFlags(&second, cudaStreamNonBlocking),
              "create other stream");
      other_stream = second;
#else
      throw std::runtime_error("GPU requested from a CPU-only test binary");
#endif
    } else {
      stream = &cpu_stream;
      other_stream = &cpu_other_stream;
    }
  }
  ~Environment() {
#ifdef INFINIOPS_TEST_CUDA
    if (gpu) {
      if (other_stream)
        cudaStreamDestroy(static_cast<cudaStream_t>(other_stream));
      if (stream)
        cudaStreamDestroy(static_cast<cudaStream_t>(stream));
    }
#endif
  }
  void sync() const {
#ifdef INFINIOPS_TEST_CUDA
    if (gpu) {
      checked(cudaGetLastError(), "kernel launch");
      checked(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)),
              "stream synchronize");
    }
#endif
  }
  void sync_all() const {
#ifdef INFINIOPS_TEST_CUDA
    if (gpu)
      checked(cudaDeviceSynchronize(), "device synchronize");
#endif
  }
  Handle handle() const {
    Handle value;
    value.set_stream(stream);
    return value;
  }
};

template <class T> struct Type;
#define ADD_MATRIX_TYPE(cpp, code, text)                                       \
  template <> struct Type<cpp> {                                               \
    static constexpr DataType dtype = DataType::code;                          \
    static constexpr const char *name = text;                                  \
  }
ADD_MATRIX_TYPE(std::int8_t, kInt8, "i8");
ADD_MATRIX_TYPE(std::uint8_t, kUInt8, "u8");
ADD_MATRIX_TYPE(std::int16_t, kInt16, "i16");
ADD_MATRIX_TYPE(std::uint16_t, kUInt16, "u16");
ADD_MATRIX_TYPE(std::int32_t, kInt32, "i32");
ADD_MATRIX_TYPE(std::uint32_t, kUInt32, "u32");
ADD_MATRIX_TYPE(std::int64_t, kInt64, "i64");
ADD_MATRIX_TYPE(std::uint64_t, kUInt64, "u64");
ADD_MATRIX_TYPE(Half, kFloat16, "f16");
ADD_MATRIX_TYPE(BFloat, kBFloat16, "bf16");
ADD_MATRIX_TYPE(float, kFloat32, "f32");
ADD_MATRIX_TYPE(double, kFloat64, "f64");
#undef ADD_MATRIX_TYPE

template <class T>
constexpr bool reduced = std::is_same_v<T, Half> || std::is_same_v<T, BFloat>;
template <class T> T number(long double value) {
  if constexpr (reduced<T>)
    return T::FromFloat(static_cast<float>(value));
  else
    return static_cast<T>(value);
}
template <class T> long double numeric(T value) {
  if constexpr (reduced<T>)
    return value.ToFloat();
  else
    return value;
}
// Independent host oracle, frozen before testing a candidate. Fixed sm80 Add
// SASS has FMUL+FADD for f32, DFMA for f64, and float FFMA then a conversion
// for f16/bf16. The baseline CPU build uses the native source's two-step
// expression.
template <class T> T reference(T left, T right, double alpha, bool nvidia) {
  if constexpr (reduced<T>) {
    if (nvidia)
      return T::FromFloat(
          std::fma(static_cast<float>(alpha), right.ToFloat(), left.ToFloat()));
    volatile float product = static_cast<float>(alpha) * right.ToFloat();
    volatile float sum = left.ToFloat() + product;
    return T::FromFloat(sum);
  } else if constexpr (std::is_floating_point_v<T>) {
    if constexpr (std::is_same_v<T, double>)
      if (nvidia)
        return std::fma(alpha, right, left);
    volatile T product = static_cast<T>(alpha) * right;
    volatile T sum = left + product;
    return sum;
  } else {
    // All integer inputs/alpha in this suite stay within the type's legal
    // arithmetic range. Do not manufacture signed-overflow expectations.
    return static_cast<T>(left + static_cast<T>(alpha) * right);
  }
}
template <class T>
void equal(const std::vector<T> &actual, const std::vector<T> &expected,
           const char *label) {
  require(actual.size() == expected.size(), std::string(label) + ": size");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    bool ok;
    if constexpr (std::is_integral_v<T>)
      ok = actual[i] == expected[i];
    else if (std::isnan(numeric(expected[i])))
      ok = std::isnan(numeric(actual[i]));
    else
      ok = std::memcmp(&actual[i], &expected[i], sizeof(T)) == 0;
    require(ok, std::string(label) + ": element " + std::to_string(i));
  }
}

template <class T> struct Buffer {
  Environment &env;
  std::vector<T> host;
  void *gpu_data = nullptr;
  Buffer(Environment &environment, const std::vector<T> &values)
      : env(environment), host(values.size()) {
    require(!values.empty(), "physical fixture storage must be nonempty");
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu)
      checked(cudaMalloc(&gpu_data, host.size() * sizeof(T)), "allocate");
#endif
    upload(values);
  }
  ~Buffer() {
#ifdef INFINIOPS_TEST_CUDA
    if (gpu_data)
      cudaFree(gpu_data);
#endif
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  void *data() const {
    return env.gpu ? gpu_data : const_cast<T *>(host.data());
  }
  void upload(const std::vector<T> &values) {
    require(values.size() == host.size(), "upload size mismatch");
    std::copy(values.begin(), values.end(), host.begin());
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu) {
      checked(cudaMemcpyAsync(gpu_data, host.data(), host.size() * sizeof(T),
                              cudaMemcpyHostToDevice,
                              static_cast<cudaStream_t>(env.stream)),
              "upload");
      env.sync();
    }
#endif
  }
  std::vector<T> download() const {
    env.sync();
    auto result = host;
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu) {
      checked(cudaMemcpyAsync(result.data(), gpu_data, host.size() * sizeof(T),
                              cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(env.stream)),
              "download");
      env.sync();
    }
#endif
    return result;
  }
  Tensor view(const Tensor::Shape &shape,
              const Tensor::Strides &strides) const {
    return Tensor(data(), shape, Type<T>::dtype, env.device, strides);
  }
  Tensor view(const Tensor::Shape &shape) const {
    return Tensor(data(), shape, Type<T>::dtype, env.device);
  }
};

struct Suite {
  std::set<std::string> cases;
  template <class Function> void run(std::string name, Function function) {
    require(cases.insert(name).second, "duplicate test name: " + name);
    try {
      function();
      std::cout << "PASS " << name << '\n';
    } catch (const std::exception &error) {
      throw std::runtime_error(name + ": " + error.what());
    }
  }
};

template <class T> void type_cases(Environment &env, Suite &suite) {
  const std::string name = Type<T>::name;
  const Config config = Add::DefaultConfig(env.device.type());
  require(config.implementation_index() == 0, "Add default slot changed");
  auto handle = env.handle();
  const double live = std::is_integral_v<T> ? 2.0 : 0.5;
  std::vector<T> source(12, number<T>(79)),
      right{number<T>(2), number<T>(4), number<T>(8)};
  const std::vector<T> poison(12, number<T>(97));
  for (std::size_t row = 0; row < 2; ++row)
    for (std::size_t col = 0; col < 3; ++col)
      source[row * 7 + col * 2] = number<T>(row * 3 + col + 1);
  Buffer<T> a(env, source), b(env, right), out(env, poison);
  const Tensor av = a.view({2, 3}, {7, 2}), bv = b.view({1, 3}),
               ov = out.view({2, 3}, {7, 2});
  const auto verify = [&](double alpha) {
    auto expected = poison;
    for (std::size_t row = 0; row < 2; ++row)
      for (std::size_t col = 0; col < 3; ++col) {
        const auto index = row * 7 + col * 2;
        expected[index] = reference(source[index], right[col], alpha, env.gpu);
      }
    equal(out.download(), expected, "broadcast/stride output and guards");
    equal(a.download(), source, "readonly input/guards");
    equal(b.download(), right, "readonly other");
  };
  require(Add::CanMake(config, av, bv, 2.0, ov) &&
              Add::CanMake(config, av, bv, ov),
          "Add constructor query rejected tested type");
  for (int prepare_full = 0; prepare_full != 2; ++prepare_full) {
    auto plan = prepare_full ? Add::Make(config, av, bv, 2.0, ov)
                             : Add::Make(config, av, bv, ov);
    for (int execute_full = 0; execute_full != 2; ++execute_full)
      suite.run(name + "/prepared-" + std::to_string(prepare_full) + "-" +
                    std::to_string(execute_full),
                [&] {
                  out.upload(poison);
                  if (execute_full)
                    (*plan)(handle, av, bv, live, ov);
                  else
                    (*plan)(handle, av, bv, ov);
                  verify(execute_full ? live : 1.0);
                });
  }
  for (int full = 0; full != 2; ++full)
    suite.run(name + "/call-" + std::to_string(full), [&] {
      out.upload(poison);
      if (full)
        Add::Call(handle, config, av, bv, live, ov);
      else
        Add::Call(handle, config, av, bv, ov);
      verify(full ? live : 1.0);
#ifdef INFINIOPS_TEST_ADD_V2
      out.upload(poison);
      Context context(env.device);
      if (env.gpu)
        context.stream = env.stream;
      if (full)
        functional::add_v2(context, av, bv, ov, {live});
      else
        functional::add_v2(context, av, bv, ov);
      verify(full ? live : 1.0);
#endif
    });

  for (int alias = 0; alias != 2; ++alias)
    for (int prepared = 0; prepared != 2; ++prepared)
      suite.run(name + "/exact-alias-" + std::to_string(alias) + "-" +
                    std::to_string(prepared),
                [&] {
                  const std::vector<T> x{number<T>(1), number<T>(3),
                                         number<T>(5), number<T>(7)};
                  const std::vector<T> y{number<T>(2), number<T>(4),
                                         number<T>(6), number<T>(8)};
                  Buffer<T> left(env, x), other(env, y);
                  const Tensor left_view = left.view({4}),
                               other_view = other.view({4});
                  // Same view object for out=input; a distinct view sharing
                  // exact storage for out=other. Partial/broadcast overlaps are
                  // deliberately not claimed.
                  const Tensor alias_view = other.view({4});
                  const Tensor &output_view = alias ? alias_view : left_view;
                  if (prepared) {
                    auto plan =
                        Add::Make(config, left_view, other_view, output_view);
                    (*plan)(handle, left_view, other_view, 2.0, output_view);
                  } else
                    Add::Call(handle, config, left_view, other_view, 2.0,
                              output_view);
                  std::vector<T> expected;
                  for (std::size_t i = 0; i < x.size(); ++i)
                    expected.push_back(reference(x[i], y[i], 2.0, env.gpu));
                  equal(alias ? other.download() : left.download(), expected,
                        "exact alias output");
                  equal(alias ? left.download() : other.download(),
                        alias ? x : y, "non-output input unchanged");
#ifdef INFINIOPS_TEST_ADD_V2
                  left.upload(x);
                  other.upload(y);
                  Context context(env.device);
                  if (env.gpu) {
                    context.stream = env.stream;
                    require(!sdk::global_registry().can_prepare<contracts::AddV2>(
                                context, {left_view, other_view, output_view}, {2.0}),
                            "modern Add qualified NVIDIA restricted output alias");
                  } else {
                    auto plan = functional::prepare_add_v2(
                        context, left_view, other_view, output_view, {2.0});
                    plan.call(context, {left_view, other_view, output_view});
                    equal(alias ? other.download() : left.download(), expected,
                          "modern exact alias output");
                    equal(alias ? left.download() : other.download(),
                          alias ? x : y, "modern non-output input unchanged");
                  }
#endif
                });

  suite.run(name + "/owning-rank10-and-address-rebind", [&] {
    std::unique_ptr<Operator<Add>> plan;
    std::unique_ptr<Buffer<T>> old_a, old_b, old_out;
    {
      Tensor::Shape shape(10, 1);
      shape.back() = 4;
      old_a =
          std::make_unique<Buffer<T>>(env, std::vector<T>(4, number<T>(31)));
      old_b =
          std::make_unique<Buffer<T>>(env, std::vector<T>(4, number<T>(32)));
      old_out =
          std::make_unique<Buffer<T>>(env, std::vector<T>(4, number<T>(33)));
      const auto x = old_a->view(shape), y = old_b->view(shape),
                 z = old_out->view(shape);
      plan = Add::Make(config, x, y, 2.0, z);
    }
    // The original TensorViews and heap-backed shape containers are gone.
    std::vector<Tensor::Shape> disturb(100, Tensor::Shape(20, 999));
    const std::vector<T> x{number<T>(1), number<T>(3), number<T>(5),
                           number<T>(7)};
    const std::vector<T> y{number<T>(2), number<T>(4), number<T>(6),
                           number<T>(8)};
    Buffer<T> left(env, x), other(env, y),
        result(env, std::vector<T>(4, number<T>(91)));
    require(left.data() != old_a->data() && other.data() != old_b->data() &&
                result.data() != old_out->data(),
            "address-rebind fixture accidentally reused storage");
    old_a.reset();
    old_b.reset();
    old_out.reset();
    Tensor::Shape shape(10, 1);
    shape.back() = 4;
    std::vector<T> expected;
    for (std::size_t i = 0; i < x.size(); ++i)
      expected.push_back(reference(x[i], y[i], 2.0, env.gpu));
    (*plan)(handle, left.view(shape), other.view(shape), 2.0,
            result.view(shape));
    equal(result.download(), expected, "destroyed prepare views/buffers");
    equal(left.download(), x, "rebound input readonly");
  });
  suite.run(name + "/empty", [&] {
    const std::vector<T> sentinel{number<T>(17)};
    Buffer<T> left(env, sentinel), other(env, sentinel), result(env, sentinel);
    const auto x = left.view({0, 3}), y = other.view({0, 3}),
               z = result.view({0, 3});
    Add::Call(handle, config, x, y, 1.0, z);
    auto plan = Add::Make(config, x, y, z);
    plan->set_stream(env.stream);
    (*plan)(x, y, z);
    equal(result.download(), sentinel, "empty output guard");
    equal(left.download(), sentinel, "empty input guard");
  });
  suite.run(name + "/rank0-scalar", [&] {
    Buffer<T> left(env, {number<T>(8)}), other(env, {number<T>(7)}),
        result(env, {number<T>(91)});
    Add::Call(handle, config, left.view({}), other.view({}), 2.0,
              result.view({}));
    equal(result.download(), std::vector<T>{number<T>(22)}, "scalar output");
  });
  if constexpr (std::is_integral_v<T> && sizeof(T) == 8)
    suite.run(name + "/above-double-integer-precision", [&] {
      const T large = (T{1} << 54) + 1;
      Buffer<T> left(env, {large, static_cast<T>(large + 2)}),
          other(env, {T{3}, T{4}}), result(env, {T{0}, T{0}});
      Add::Call(handle, config, left.view({2}), other.view({2}), 2.0,
                result.view({2}));
      equal(
          result.download(),
          std::vector<T>{static_cast<T>(large + 6), static_cast<T>(large + 10)},
          "64-bit integer precision");
    });
  if constexpr (reduced<T> || std::is_floating_point_v<T>)
    suite.run(name + "/floating-rounding-and-specials", [&] {
      const long double infinity = std::numeric_limits<long double>::infinity();
      const long double nan = std::numeric_limits<long double>::quiet_NaN();
      std::vector<T> x{number<T>(1.25), number<T>(-0.0L), number<T>(infinity),
                       number<T>(nan), number<T>(-2.5)};
      std::vector<T> y{number<T>(0.5), number<T>(-0.0L), number<T>(1),
                       number<T>(1), number<T>(0.125)};
      if constexpr (reduced<T>) {
        T tiny{};
        tiny.bits = 1;
        x.push_back(tiny);
        y.push_back(tiny);
      } else {
        x.push_back(std::numeric_limits<T>::denorm_min());
        y.push_back(std::numeric_limits<T>::denorm_min());
      }
      std::vector<T> expected;
      for (std::size_t i = 0; i < x.size(); ++i)
        expected.push_back(reference(x[i], y[i], 0.5, env.gpu));
      Buffer<T> left(env, x), other(env, y),
          result(env, std::vector<T>(x.size(), number<T>(97)));
      const Tensor::Shape shape{x.size()};
      Add::Call(handle, config, left.view(shape), other.view(shape), 0.5,
                result.view(shape));
      equal(result.download(), expected, "floating precision/classification");
      const double epsilon = std::is_same_v<T, Half>     ? std::ldexp(1.0, -10)
                             : std::is_same_v<T, BFloat> ? std::ldexp(1.0, -7)
                             : std::is_same_v<T, float>  ? std::ldexp(1.0, -23)
                                                         : std::ldexp(1.0, -52);
      const T cancel_left = number<T>(-1),
              cancel_right = number<T>(1 - epsilon);
      Buffer<T> cancellation_a(env, {cancel_left}),
          cancellation_b(env, {cancel_right}),
          cancellation_out(env, {number<T>(97)});
      const double cancellation_alpha = 1 + epsilon;
      Add::Call(handle, config, cancellation_a.view({1}),
                cancellation_b.view({1}), cancellation_alpha,
                cancellation_out.view({1}));
      equal(cancellation_out.download(),
            std::vector<T>{reference(cancel_left, cancel_right,
                                     cancellation_alpha, env.gpu)},
            "fixed CPU/GPU cancellation rounding");
    });
}

// Owns storage and complete view metadata. Public MakeReturnValue must preserve
// this result type, while explicit-out calls remain void.
struct OwnedTensor {
  using Shape = Tensor::Shape;
  std::shared_ptr<Buffer<float>> storage;
  Tensor value;
  inline static Environment *environment = nullptr;
  OwnedTensor(std::shared_ptr<Buffer<float>> data, const Shape &shape)
      : storage(std::move(data)), value(storage->view(shape)) {}
  static OwnedTensor Empty(const Shape &shape, DataType dtype, Device device) {
    require(environment && dtype == DataType::kFloat32 &&
                device == environment->device,
            "TensorLike Empty received wrong type/device");
    std::size_t count = 1;
    for (auto axis : shape)
      count *= axis;
    return OwnedTensor(std::make_shared<Buffer<float>>(
                           *environment, std::vector<float>(count, -91.f)),
                       shape);
  }
  const void *data() const { return value.data(); }
  auto shape() const { return value.shape(); }
  auto strides() const { return value.strides(); }
  const DataType &dtype() const { return value.dtype(); }
  const Device &device() const { return value.device(); }
};

struct HandleStats {
  int clones = 0, destroyed = 0, allocations = 0;
  bool fail = false, empty = false;
};
struct OwnedHandle final : Handle {
  std::shared_ptr<HandleStats> stats = std::make_shared<HandleStats>();
  std::shared_ptr<int> owner = std::make_shared<int>(7);
  void *clone_stream = nullptr;
  bool cloned = false;
  ~OwnedHandle() override {
    if (cloned)
      ++stats->destroyed;
  }
  std::unique_ptr<Handle> Clone() const override {
    ++stats->clones;
    if (stats->fail)
      throw std::runtime_error("intentional Clone rejection");
    if (stats->empty)
      return {};
    auto result = std::make_unique<OwnedHandle>(*this);
    result->cloned = true;
    result->set_stream(clone_stream);
    return result;
  }
  WorkspaceLease acquire_workspace(std::size_t) const override {
    ++stats->allocations;
    throw std::runtime_error("zero-workspace Add called the allocator");
  }
};

void public_protocol(Environment &env, Suite &suite) {
  suite.run("TensorLike-return-and-explicit-out", [&] {
    OwnedTensor::environment = &env;
    OwnedTensor x(
        std::make_shared<Buffer<float>>(env, std::vector<float>{1, 2, 3, 4}),
        {2, 2});
    OwnedTensor y(
        std::make_shared<Buffer<float>>(env, std::vector<float>{2, 4}), {1, 2});
    auto full = Add::Call(x, y, 2.0);
    static_assert(std::is_same_v<decltype(full), OwnedTensor>);
    env.sync_all();
    equal(full.storage->download(), std::vector<float>{5, 10, 7, 12},
          "owned full return");
    auto short_result = Add::Call(x, y);
    env.sync_all();
    equal(short_result.storage->download(), std::vector<float>{3, 6, 5, 8},
          "owned short return");
    auto handle = env.handle();
    auto config = Add::DefaultConfig(env.device.type());
    static_assert(std::is_void_v<decltype(Add::Call(
                      handle, config, x.value, y.value, 2.0, full.value))>);
    OwnedTensor::environment = nullptr;
  });
  suite.run("derived-Clone-owner-setters-and-Graph", [&] {
    Buffer<float> left(env, {1.f, 3.f}), other(env, {2.f, 4.f}),
        out(env, {-91.f, -91.f});
    const auto a = left.view({2}), b = other.view({2}), result = out.view({2});
    auto config = Add::DefaultConfig(env.device.type());
    auto plan = Add::Make(config, a, b, 2.0, result);
    require(plan->workspace_size_in_bytes() == 0, "Add workspace changed");
    std::weak_ptr<int> old_owner;
    std::shared_ptr<HandleStats> stats;
    {
      OwnedHandle handle;
      stats = handle.stats;
      old_owner = handle.owner;
      handle.set_stream(env.stream);
      handle.clone_stream = env.other_stream;
      // The fixed old variadic const overload is ambiguous for a Derived
      // argument. Select the public Handle overload; Clone remains virtual.
      (*plan)(static_cast<const Handle &>(handle), a, b, 2.0, result);
      equal(out.download(), std::vector<float>{5, 11},
            "explicit caller stream");
      require(stats->clones == 1 && stats->allocations == 0,
              "prepared Clone/allocator count");
    }
    require(!old_owner.expired() && old_owner.use_count() == 1,
            "caller destruction lost Clone owner");
    const Operator<Add> &constant = *plan;
    constant(a, b, result);
    equal(out.download(), std::vector<float>{3, 7},
          "const short after caller death");
    require(stats->clones == 1 && stats->destroyed == 0,
            "no-Handle call recloned/released state");
    OwnedHandle replacement;
    replacement.set_stream(env.other_stream);
    replacement.clone_stream = env.other_stream;
    replacement.stats->fail = true;
    bool failed = false;
    try {
      plan->set_handle(replacement);
    } catch (const std::runtime_error &error) {
      failed = std::string(error.what()) == "intentional Clone rejection";
    }
    require(failed && !old_owner.expired() && stats->destroyed == 0,
            "Clone exception lost previous owner");
    replacement.stats->fail = false;
    plan->set_handle(replacement);
    require(old_owner.expired() && stats->destroyed == 1,
            "set_handle delayed old-owner release");
    plan->set_stream(env.stream);
    constant(a, b, 2.0, result);
    equal(out.download(), std::vector<float>{5, 11},
          "set_handle-only/manual stream");
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu) {
      require(plan->capture_safe(), "Add capture capability changed");
      cudaGraph_t graph{};
      cudaGraphExec_t executable{};
      checked(cudaStreamBeginCapture(static_cast<cudaStream_t>(env.stream),
                                     cudaStreamCaptureModeThreadLocal),
              "begin capture");
      constant(a, b, 2.0, result);
      checked(
          cudaStreamEndCapture(static_cast<cudaStream_t>(env.stream), &graph),
          "end capture");
      std::size_t nodes = 0;
      checked(cudaGraphGetNodes(graph, nullptr, &nodes), "graph nodes");
      require(nodes == 1,
              "saved Clone stream overrode manual execution stream");
      checked(cudaGraphInstantiate(&executable, graph, 0), "instantiate graph");
      checked(
          cudaGraphLaunch(executable, static_cast<cudaStream_t>(env.stream)),
          "launch graph");
      equal(out.download(), std::vector<float>{5, 11}, "graph replay");
      checked(cudaGraphExecDestroy(executable), "destroy graph executable");
      checked(cudaGraphDestroy(graph), "destroy graph");
    }
#endif
    replacement.stats->empty = true;
    plan->set_handle(replacement);
    require(replacement.stats->destroyed == 1,
            "null Clone did not release saved owner");
    constant(a, b, result);
    equal(out.download(), std::vector<float>{3, 7},
          "null Clone retained execution fields");
    require(replacement.stats->allocations == 0,
            "zero-workspace Add allocated");
  });
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || argc == 3,
            "usage: test_add_public_matrix cpu|gpu [device-index]");
    const std::string mode = argv[1];
    require(mode == "cpu" || mode == "gpu", "unknown device mode");
    Environment env(mode == "gpu", argc == 3 ? std::stoi(argv[2]) : 0);
    Suite suite;
    type_cases<std::int8_t>(env, suite);
    type_cases<std::uint8_t>(env, suite);
    type_cases<std::int16_t>(env, suite);
    type_cases<std::uint16_t>(env, suite);
    type_cases<std::int32_t>(env, suite);
    type_cases<std::uint32_t>(env, suite);
    type_cases<std::int64_t>(env, suite);
    type_cases<std::uint64_t>(env, suite);
    type_cases<Half>(env, suite);
    type_cases<BFloat>(env, suite);
    type_cases<float>(env, suite);
    type_cases<double>(env, suite);
    public_protocol(env, suite);
    require(suite.cases.size() == 164, "matrix case inventory differs");
    env.sync_all();
    std::cout << "{\"status\":\"PASS\",\"device\":\"" << mode
              << "\",\"dtypes\":12,\"cases\":" << suite.cases.size()
              << ",\"partial_overlap_qualified\":false,\"performance_"
                 "qualified\":false}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
