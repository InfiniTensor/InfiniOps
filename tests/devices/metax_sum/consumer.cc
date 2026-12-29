#include <infini/ops/contracts/sum.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <type_traits>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;

void check(mcError_t status) {
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

using Buffer = std::unique_ptr<void, decltype(&mcFree)>;
Buffer allocate(std::size_t bytes) {
  void *p = nullptr;
  if (bytes) check(mcMalloc(&p, bytes));
  return Buffer(p, mcFree);
}

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
};

// All test operands and sums are exactly representable in BF16.
template <class T> T encode(float value) {
  if constexpr (sizeof(T) == 4) return value;
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<T>(bits >> 16);
}

template <class T, class Plan>
void execute(Context ctx, Plan &plan, const Tensor &x, const Tensor &y, const Buffer &output,
             std::vector<T> &actual, const std::vector<T> &expected,
             bool measure, std::size_t tokens, bool pair) {
  auto scratch = allocate(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.get();
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
  auto stream = static_cast<mcStream_t>(ctx.stream);
  plan.run(ctx, {x, y});
  check(mcStreamSynchronize(stream));
  check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
  if (expected != actual) throw std::runtime_error("incorrect sum or output guard");
  if (measure) {
    std::array<double, 5> times{};
    for (auto &elapsed : times) {
      const auto start = std::chrono::steady_clock::now();
      for (int n = 0; n < 5; ++n) plan.run(ctx, {x, y});
      check(mcStreamSynchronize(stream));
      elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 5;
    }
    std::sort(times.begin(), times.end());
    std::cout << (sizeof(T) == 4 ? "FP32" : "BF16") << (pair ? " pair T=" : " T=") << tokens << " ms=" << times[2]
              << " workspace=" << ctx.workspace_size_in_bytes << '\n';
  }
}

template <class T>
void run_pairs(Context ctx, std::size_t tokens, bool keep, bool candidate) {
  constexpr auto dtype = sizeof(T) == 4 ? DataType::kFloat32 : DataType::kBFloat16;
  const auto inner = tokens * 256;
  std::vector<T> host(8 * inner), expected(4 * inner + 1, encode<T>(-77));
  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t col = 0; col < inner; ++col) {
      const float a = static_cast<int>((17 * row + col) % 113) - 56;
      const float b = static_cast<int>((3 * row + 11 * col) % 71) - 35;
      host[2 * row * inner + col] = encode<T>(a);
      host[(2 * row + 1) * inner + col] = encode<T>(b);
      expected[row * inner + col] = encode<T>(a + b);
    }
  }
  auto input = allocate(host.size() * sizeof(T)), output = allocate(expected.size() * sizeof(T));
  std::vector<T> actual(expected.size(), encode<T>(-77));
  check(mcMemcpy(input.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(T), mcMemcpyHostToDevice));
  Tensor x(input.get(), {1, 4, 2, tokens, 256}, dtype, ctx.device);
  Tensor y(output.get(), keep ? Tensor::Shape{1, 4, 1, tokens, 256}
                              : Tensor::Shape{1, 4, tokens, 256}, dtype, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? 2 : -3}, keep});
  if (candidate && plan.workspace_size_in_bytes() != 0)
    throw std::runtime_error("dense pair Sum unexpectedly requests workspace");
  execute(ctx, plan, x, y, output, actual, expected, true, tokens, true);
}

template <class T>
void run(Context ctx, std::size_t tokens, std::size_t width, std::size_t inner,
         bool keep, bool pitched, bool measure, bool check_workspace = false) {
  constexpr auto dtype = sizeof(T) == 4 ? DataType::kFloat32 : DataType::kBFloat16;
  const auto pitch = inner + (pitched ? 1 : 0);
  const auto rows = tokens * 16;
  std::vector<T> host(rows * width * pitch, encode<T>(-11));
  std::vector<T> expected(rows * inner + 1, encode<T>(-77));
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t col = 0; col < inner; ++col) {
      float value = 0;
      for (std::size_t k = 0; k < width; ++k) {
        float x = static_cast<int>((17 * row + 3 * col + k) % 29) - 14;
        if (width == 3 && col == 0) x = k == 0 ? 256.f : k == 1 ? 1.f : -256.f;
        host[(row * width + k) * pitch + col] = encode<T>(x);
        value += x;
      }
      expected[row * inner + col] = encode<T>(value);
    }
  }
  auto input = allocate(host.size() * sizeof(T));
  auto output = allocate(expected.size() * sizeof(T));
  std::vector<T> actual(expected.size(), encode<T>(-77));
  check(mcMemcpy(input.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(T), mcMemcpyHostToDevice));
  Tensor x(input.get(), {1, tokens, 16, width, inner}, dtype, ctx.device,
           {static_cast<Tensor::Stride>(rows * width * pitch),
            static_cast<Tensor::Stride>(16 * width * pitch), static_cast<Tensor::Stride>(width * pitch),
            static_cast<Tensor::Stride>(pitch), 1});
  Tensor y(output.get(), keep ? Tensor::Shape{1, tokens, 16, 1, inner}
                              : Tensor::Shape{1, tokens, 16, inner}, dtype, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? 3 : -2}, keep});
  if (check_workspace && plan.workspace_size_in_bytes() != 0)
    throw std::runtime_error("dense three-way Sum unexpectedly requests workspace");
  execute(ctx, plan, x, y, output, actual, expected, measure, tokens, false);
}

struct Event {
  mcEvent_t value{};
  Event() { check(mcEventCreateWithFlags(&value, mcEventDisableTiming)); }
  ~Event() { mcEventDestroy(value); }
  Event(const Event &) = delete;
};

// Hold the producer until run() returns. The timeout turns accidental
// synchronization into a test failure rather than a deadlock.
struct Gate {
  std::atomic<bool> released{false}, timeout{false};
  static void wait(void *data) {
    auto &self = *static_cast<Gate *>(data);
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!self.released.load()) {
      if (std::chrono::steady_clock::now() > limit) {
        self.timeout = true;
        return;
      }
      std::this_thread::yield();
    }
  }
};

// Walk every admitted height. The same finite-data oracle must also pass
// against an independent frozen build before enabling the candidate.
void test_dense_tail(Context ctx, std::size_t cols, bool candidate) {
  using Word = std::uint16_t;
  constexpr auto dtype = DataType::kBFloat16;
  constexpr Word guard = 0x4321;
  constexpr unsigned max_rows = 1025;
  std::vector<Word> data(max_rows * cols + 2, guard), actual(cols + 2), expected(cols + 2, guard);
  std::vector<float> slots(512 * cols), fold(slots.size());
  std::uint32_t seed = 143;
  for (unsigned row = 0; row < max_rows; ++row) {
    for (unsigned col = 0; col < cols; ++col) {
      seed = 1664525u * seed + 1013904223u;
      Word word = static_cast<Word>((seed & 0x807fu) | ((104u + (seed >> 26)) << 7));
      if (col == 0) word = encode<Word>(1.f);
      if (col == 1) word = 0x8000;
      if (col == 2) word = encode<Word>(row == 0 ? 0x1p80f : row == 1 ? 7.f :
                                        row == 512 ? -0x1p80f : row == 575 ? 2.f : 0.f);
      if (col == 3) word = encode<Word>(row == 0 ? 1.f : row == 1 ? 1.f / 256 : 0.f);
      if (col == 4) word = encode<Word>(row == 1024 ? 3.f : 0.f);
      data[1 + row * cols + col] = word;
    }
  }
  auto in = allocate(2 * data.size()), out = allocate(2 * actual.size());
  check(mcMemcpy(in.get(), data.data(), 2 * data.size(), mcMemcpyHostToDevice));
  Stream other, producer;
  Event ready;
  const auto original = ctx.stream;
  for (unsigned rows = 1; rows <= max_rows; ++rows) {
    for (unsigned col = 0; col < cols; ++col) {
      std::uint32_t bits = std::uint32_t(data[1 + (rows - 1) * cols + col]) << 16;
      float value;
      std::memcpy(&value, &bits, sizeof(value));
      slots[((rows - 1) % 512) * cols + col] += value;
    }
    if (rows < 576) continue;
    fold = slots;
    for (std::size_t gap = fold.size() / 2; gap >= cols; gap /= 2)
      for (std::size_t i = 0; i < gap; ++i) fold[i] += fold[i + gap];
    for (unsigned col = 0; col < cols; ++col) {
      std::uint32_t bits;
      std::memcpy(&bits, &fold[col], sizeof(bits));
      expected[1 + col] = static_cast<Word>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
    std::fill(actual.begin(), actual.end(), guard);
    check(mcMemcpy(out.get(), actual.data(), 2 * actual.size(), mcMemcpyHostToDevice));
    const bool keep = rows % 2;
    Tensor x(static_cast<Word *>(in.get()) + 1, {rows, cols}, dtype, ctx.device);
    Tensor y(static_cast<Word *>(out.get()) + 1,
             keep ? Tensor::Shape{1, cols} : Tensor::Shape{cols}, dtype, ctx.device);
    ctx.stream = original;
    ctx.workspace = nullptr;
    ctx.workspace_size_in_bytes = 0;
    auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? -2 : 0}, keep});
    const auto bytes = plan.workspace_size_in_bytes();
    if (candidate && bytes) throw std::runtime_error("dense tail path requested workspace");
    auto scratch = allocate(bytes);
    ctx.workspace = scratch.get();
    ctx.workspace_size_in_bytes = bytes;
    if (keep) ctx.stream = other.value;
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    plan.run(ctx, {x, y});
    check(mcStreamSynchronize(stream));
    if (candidate && (rows == 577 || rows == 825 || rows == 1025)) {
      Gate gate;
      struct Release {
        Gate &gate;
        mcStream_t stream;
        ~Release() { gate.released = true; mcStreamSynchronize(stream); }
      } release{gate, producer.value};
      check(mcLaunchHostFunc(producer.value, Gate::wait, &gate));
      check(mcEventRecord(ready.value, producer.value));
      check(mcStreamWaitEvent(stream, ready.value, 0));
      plan.run(ctx, {x, y});
      gate.released = true;
      check(mcStreamSynchronize(stream));
      if (gate.timeout.load()) throw std::runtime_error("dense tail host blocked");
    }
    check(mcMemcpy(actual.data(), out.get(), 2 * actual.size(), mcMemcpyDeviceToHost));
    if (actual != expected) {
      auto i = std::mismatch(actual.begin(), actual.end(), expected.begin()).first - actual.begin();
      std::cerr << "dense tail mismatch " << rows << "x" << cols << " at " << i
                << " actual " << actual[i] << " expected " << expected[i] << "\n";
      throw std::runtime_error("dense tail bits or guard changed");
    }
  }
  std::vector<Word> after(data.size());
  check(mcMemcpy(after.data(), in.get(), 2 * data.size(), mcMemcpyDeviceToHost));
  if (data != after) throw std::runtime_error("dense tail mutated input");
  std::cout << "PASS dense tail 450 heights x " << cols << "\n";
}

// A leading singleton leaves the collapsed mcDNN descriptors unchanged,
// but deliberately bypasses the 2-D fast path. Exercise the same prepared
// plans on a second stream and on storage offset by one BF16 word.
void test_dense_edges(Context ctx, std::size_t rows, std::size_t cols, bool specialized) {
  using Word = std::uint16_t;
  constexpr auto dtype = DataType::kBFloat16;
  constexpr Word guard = 0x4391;
  const auto n = rows * cols;
  auto in = allocate((n + 2) * sizeof(Word)), out = allocate((cols + 2) * sizeof(Word));
  auto x = [&](unsigned offset, bool folded) {
    return Tensor(static_cast<Word *>(in.get()) + offset,
                  folded ? Tensor::Shape{1, rows, cols} : Tensor::Shape{rows, cols}, dtype, ctx.device);
  };
  auto y = [&](unsigned offset, bool folded) {
    return Tensor(static_cast<Word *>(out.get()) + offset,
                  folded ? Tensor::Shape{1, cols} : Tensor::Shape{cols}, dtype, ctx.device);
  };
  auto dense = functional::prepare_sum(ctx, x(0, false), y(0, false), {std::vector<std::int64_t>{-2}, false});
  auto control = functional::prepare_sum(ctx, x(0, true), y(0, true), {std::vector<std::int64_t>{1}, false});
  if (dense.workspace_size_in_bytes() != (specialized ? 0 : control.workspace_size_in_bytes()))
    throw std::runtime_error("dense column Sum boundary dispatch");
  Stream other;
  auto scratch = allocate(control.workspace_size_in_bytes());
  std::vector<Word> data(n + 2), after(n + 2), poison(cols + 2, guard);
  for (unsigned offset : {0u, 1u}) {
    if (offset) ctx.stream = other.value;
    std::fill(data.begin(), data.end(), guard);
    auto *p = data.data() + offset;
    std::fill_n(p, n, Word{0});
    for (std::size_t j = 0; j < cols; ++j) {
      p[(rows - 1) * cols + j] = encode<Word>(float((j + offset) % 61 + 1));
      if (j % 8 == 1) p[j] = 0x7fc3; // quiet NaN
      if (j % 8 == 2) p[512 * cols + j] = 0xff81; // signaling NaN
      if (j % 8 == 3) { p[j] = 0x7f80; p[cols + j] = 0xff80; }
      if (j % 8 == 4) { p[j] = 0xffc5; p[512 * cols + j] = 0x7fc3; }
      if (j % 8 == 5) { p[j] = 0x7f7f; p[cols + j] = 0xff7f; }
      if (j % 8 == 6) p[j] = 0x0001;
      if (j % 8 == 7) p[j] = 0x8000;
    }
    check(mcMemcpy(in.get(), data.data(), data.size() * sizeof(Word), mcMemcpyHostToDevice));
    auto run = [&](auto &op, bool folded) {
      check(mcMemcpy(out.get(), poison.data(), poison.size() * sizeof(Word), mcMemcpyHostToDevice));
      ctx.workspace_size_in_bytes = op.workspace_size_in_bytes();
      ctx.workspace = ctx.workspace_size_in_bytes ? scratch.get() : nullptr;
      op.run(ctx, {x(offset, folded), y(offset, folded)});
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      auto result = poison;
      check(mcMemcpy(result.data(), out.get(), result.size() * sizeof(Word), mcMemcpyDeviceToHost));
      check(mcMemcpy(after.data(), in.get(), after.size() * sizeof(Word), mcMemcpyDeviceToHost));
      if (data != after || result.back() != guard || result[offset ? 0 : cols] != guard ||
          result[offset] != encode<Word>(float(1 + offset)))
        throw std::runtime_error("dense column Sum boundary write or tail");
      return result;
    };
    const auto expected = run(control, true);
    const auto actual = run(dense, false);
    if (expected != actual) {
      const auto i = std::mismatch(expected.begin(), expected.end(), actual.begin()).first - expected.begin();
      std::cerr << "dense edge " << rows << "x" << cols << " offset " << offset << " word " << i
                << " expected " << expected[i] << " actual " << actual[i] << "\n";
      throw std::runtime_error("dense column Sum differs from folded mcDNN");
    }
  }
}

const Policy four{"metax.maca.sum.four"};

template <bool Four>
void test_streams(Context ctx) {
  constexpr auto dtype = DataType::kBFloat16;
  constexpr std::size_t width = Four ? 4 : 3, rows = Four ? 2 : 1;
  constexpr auto bytes = rows * 128 * sizeof(std::uint16_t);
  auto x = [&](void *p) {
    if constexpr (Four) return Tensor(p, {rows, width, 128}, dtype, ctx.device);
    return Tensor(p, {3, 16, 8}, dtype, ctx.device);
  };
  auto y = [&](void *p) {
    if constexpr (Four) return Tensor(p, {rows, 128}, dtype, ctx.device);
    return Tensor(p, {16, 8}, dtype, ctx.device);
  };
  auto input = allocate(width * bytes), output = allocate(bytes);
  auto other_input = allocate(width * bytes), other_output = allocate(bytes);
  auto source = allocate(width * bytes), sink = allocate(bytes);
  std::array<std::uint16_t, rows * width * 128> values{};
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t i = row * width * 128; i < (row * width + 1) * 128; ++i) {
      values[i] = encode<std::uint16_t>(1.f);
      values[i + 128] = encode<std::uint16_t>(1.f / 256);
      values[i + 256] = encode<std::uint16_t>(1.f / 512);
    }
  }
  values.back() = 0x7fc0;
  check(mcMemcpy(source.get(), values.data(), width * bytes, mcMemcpyHostToDevice));
  check(mcMemset(other_input.get(), 0, width * bytes));
  auto plan = functional::prepare_sum(ctx, x(input.get()), y(output.get()),
                                      {std::vector<std::int64_t>{Four ? 1 : 0}, false}, Four ? four : Policy{});
  Stream producer, reduction, consumer;
  Event ready, done, final;
  Gate gate;
  // Keep the callback data alive even if submission throws.
  struct Release {
    Gate &gate;
    mcStream_t stream;
    ~Release() { gate.released = true; mcStreamSynchronize(stream); }
  } release{gate, producer.value};
  check(mcLaunchHostFunc(producer.value, Gate::wait, &gate));
  check(mcMemcpyAsync(other_input.get(), source.get(), width * bytes, mcMemcpyDeviceToDevice, producer.value));
  check(mcEventRecord(ready.value, producer.value));
  check(mcStreamWaitEvent(reduction.value, ready.value, 0));
  ctx.stream = reduction.value;
  plan.run(ctx, {x(other_input.get()), y(other_output.get())});
  gate.released = true;
  check(mcEventRecord(done.value, reduction.value));
  check(mcStreamWaitEvent(consumer.value, done.value, 0));
  check(mcMemcpyAsync(sink.get(), other_output.get(), bytes, mcMemcpyDeviceToDevice, consumer.value));
  check(mcEventRecord(final.value, consumer.value));
  check(mcEventSynchronize(final.value));
  if (gate.timeout.load()) throw std::runtime_error("Sum unexpectedly synchronized");
  std::array<std::uint16_t, rows * 128> actual{};
  check(mcMemcpy(actual.data(), sink.get(), bytes, mcMemcpyDeviceToHost));
  if (!std::all_of(actual.begin(), actual.end() - 1, [](auto v) { return v == 0x3f81; }) ||
      (actual.back() & 0x7fff) <= 0x7f80)
    throw std::runtime_error("bad event ordering, BF16 rounding or NaN");

  mcCtx_t primary{}, alternate{};
  check(mcCtxGetCurrent(&primary));
  check(mcCtxCreate(&alternate, 0, ctx.device.index()));
  auto restore = [primary](auto value) { mcCtxDestroy(value); mcCtxSetCurrent(primary); };
  std::unique_ptr<std::remove_pointer_t<mcCtx_t>, decltype(restore)> owner(alternate, restore);
  Stream foreign;
  auto bx = allocate(width * bytes), by = allocate(bytes);
  ctx.stream = foreign.value;
  auto rejected = [&](void *in, void *out) {
    try {
      plan.run(ctx, {x(in), y(out)});
      return false;
    } catch (const std::invalid_argument &) {
      return true;
    }
  };
  if (!rejected(bx.get(), by.get())) throw std::runtime_error("Sum accepted another context");
  check(mcCtxSetCurrent(primary));
  bool wrong_stream = rejected(input.get(), output.get());
  check(mcCtxSetCurrent(alternate));
  if (!wrong_stream) throw std::runtime_error("Sum accepted a foreign stream");
  std::cout << "PASS rebinding, async, BF16 rounding, NaN, context and stream rejection\n";
}

// BF16 column sums with two guards and offset input/output addresses.
void test_columns(Context ctx, std::size_t width, bool keep, bool candidate, bool transpose = false) {
  using T = std::uint16_t;
  constexpr auto dtype = DataType::kBFloat16;
  std::vector<T> host(4096 * width + 2, 0);
  std::vector<T> expected(width + 2, 0xdead), actual = expected;
  const bool specialized = width == 1152 || width == 4304;
  for (std::size_t col = 0; col < width; ++col) {
    T *p = host.data() + 1 + col;
    auto &result = expected[col + 1];
    // Adjacent widths exercise the fallback with exact, order-independent data.
    switch (specialized ? col % 7 : 6) {
    case 0:
      // Cancel before adding the unit at row 1.
      p[0] = encode<T>(0x1p80f);
      p[512 * width] = encode<T>(-0x1p80f);
      p[width] = result = encode<T>(1);
      break;
    case 1:
      // The unit is lost before the large terms meet.
      p[0] = encode<T>(0x1p80f);
      p[width] = encode<T>(-0x1p80f);
      p[512 * width] = encode<T>(1);
      result = 0;
      break;
    case 2:
      p[0] = encode<T>(256);
      p[512 * width] = encode<T>(1);
      p[1024 * width] = encode<T>(-256);
      result = encode<T>(1);
      break;
    case 3:
      p[0] = 0x7f80;
      p[width] = 0xff80;
      result = 0x7fff;
      break;
    case 4:
      p[4095 * width] = 0xff81;
      result = 0x7fff;
      break;
    case 5:
      for (unsigned row = 0; row < 4096; ++row) p[row * width] = 0x8000;
      result = 0;
      break;
    default:
      p[4095 * width] = result = encode<T>(static_cast<float>(col % 127 + 1));
    }
  }
  if (transpose) {
    auto dense = host;
    for (std::size_t col = 0; col < width; ++col)
      for (std::size_t row = 0; row < 4096; ++row)
        host[1 + col * 4096 + row] = dense[1 + row * width + col];
  }
  auto input = allocate(host.size() * sizeof(T)), output = allocate(actual.size() * sizeof(T));
  check(mcMemcpy(input.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(T), mcMemcpyHostToDevice));
  auto x_at = [&](void *base) {
    auto *ptr = static_cast<T *>(base) + 1;
    if (transpose) return Tensor(ptr, {4096, width}, dtype, ctx.device, {1, 4096});
    return Tensor(ptr, {4096, width}, dtype, ctx.device);
  };
  auto x = x_at(input.get());
  Tensor y(static_cast<T *>(output.get()) + 1, keep ? Tensor::Shape{1, width} : Tensor::Shape{width},
           dtype, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? 0 : -2}, keep});
  if (candidate && specialized && plan.workspace_size_in_bytes() != 0)
    throw std::runtime_error("dense column Sum unexpectedly requests workspace");
  auto scratch = allocate(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.get();
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
  plan.run(ctx, {x, y});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
  if (actual != expected) throw std::runtime_error("column Sum order, NaN payload or guard");

  if (transpose) {
    Stream other;
    ctx.stream = other.value;
    auto alt = allocate(host.size() * sizeof(T));
    // Use a distinct input and order the reset on the same nonblocking
    // stream as the reduction. Default-stream memset can race this launch.
    host[1 + 6 * 4096 + 4095] = expected[7] = encode<T>(-71);
    check(mcMemcpyAsync(alt.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice, other.value));
    check(mcMemsetAsync(output.get(), 0, actual.size() * sizeof(T), other.value));
    expected.front() = expected.back() = 0;
    plan.run(ctx, {x_at(alt.get()), y});
    check(mcStreamSynchronize(other.value));
    check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
    std::vector<T> unchanged(host.size());
    check(mcMemcpy(unchanged.data(), alt.get(), host.size() * sizeof(T), mcMemcpyDeviceToHost));
    if (unchanged != host) throw std::runtime_error("BF16 input bytes changed");
    if (actual != expected) throw std::runtime_error("BF16 rebind or output guard failed");
  }
  std::cout << "PASS column BF16 width=" << width << " transpose=" << transpose << " workspace=" << plan.workspace_size_in_bytes() << '\n';
}

// Exercise the same prepared plan across changing input and output alignment.
// The scalar reference follows the pinned C500 tree, including FP32 rounding.
void test_last_rebind(Context ctx, std::size_t width = 4096, bool transpose = false, bool keep = false) {
  const std::size_t rows = transpose ? 256 : 331;
  constexpr auto dtype = DataType::kFloat32;
  constexpr auto guard = 0x42aa1234u;
  std::vector<float> host(rows * width + 8, -37.f), after(host.size());
  std::vector<std::uint32_t> expected(rows + 8, guard), actual(expected);
  auto input = allocate(host.size() * sizeof(float)), output = allocate(actual.size() * sizeof(float));
  auto x = [&](std::size_t offset) {
    auto *ptr = static_cast<float *>(input.get()) + offset;
    if (transpose) return Tensor(ptr, {1, rows, width}, dtype, ctx.device, {256, 1, 256});
    return Tensor(ptr, {1, rows, width}, dtype, ctx.device);
  };
  auto y = [&](void *ptr, std::size_t offset) {
    return Tensor(static_cast<float *>(ptr) + offset,
                  keep ? Tensor::Shape{1, rows, 1} : Tensor::Shape{1, rows}, dtype, ctx.device);
  };
  auto plan = functional::prepare_sum(ctx, x(4), y(output.get(), 4), {std::vector<std::int64_t>{keep ? -1 : 2}, keep});
  if (plan.workspace_size_in_bytes()) throw std::runtime_error("FP32 Sum requested workspace");
  for (auto offset : {4u, 5u}) {
    try {
      plan.run(ctx, {x(4), y(input.get(), offset)});
      throw std::runtime_error("FP32 Sum accepted overlapping storage");
    } catch (const std::invalid_argument &) {
    }
  }

  Stream alternate;
  const auto original = ctx.stream;
  for (auto offset : {4u, 1u, 2u, 3u, 4u}) {
    ctx.stream = offset % 2 ? alternate.value : original;
    const auto dst = 5 - offset;
    std::fill(actual.begin(), actual.end(), guard);
    expected = actual;
    for (std::size_t row = 0; row < rows; ++row) {
      auto *p = host.data() + offset + row * width;
      std::fill_n(p, width, 1.f);
      p[0] = 0x1p80f;
      p[1 + (row * 137 + offset) % (width - 1)] = -0x1p80f;
      if (row % 3 == 0) {
        // Competing NaNs at every fold distance, including the last chunk.
        const std::uint32_t first = 0x7fc01234u, second = 0xff810000u + row;
        const auto distance = 1u << (row / 3 % 9);
        std::memcpy(p, &first, sizeof(first));
        std::memcpy(p + ((width - 1 - distance) / 512) * 512 + distance, &second, sizeof(second));
        expected[dst + row] = second | 0x00400000u;
      } else {
        std::array<float, 512> partial{};
        for (std::size_t i = 0; i < width; ++i) partial[i % 512] += p[i];
        for (std::size_t step = 256; step; step /= 2)
          for (std::size_t i = 0; i < step; ++i) partial[i] += partial[i + step];
        std::memcpy(&expected[dst + row], &partial[0], sizeof(float));
      }
    }
    auto packed = host;
    if (transpose)
      for (std::size_t j = 0; j < width; ++j)
        for (std::size_t i = 0; i < rows; ++i)
          packed[offset + j * rows + i] = host[offset + i * width + j];
    check(mcMemcpy(input.get(), packed.data(), packed.size() * sizeof(float), mcMemcpyHostToDevice));
    check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(float), mcMemcpyHostToDevice));
    plan.run(ctx, {x(offset), y(output.get(), dst)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(float), mcMemcpyDeviceToHost));
    check(mcMemcpy(after.data(), input.get(), host.size() * sizeof(float), mcMemcpyDeviceToHost));
    if (actual != expected || std::memcmp(after.data(), packed.data(), host.size() * sizeof(float)))
      throw std::runtime_error("FP32 Sum rebind, rounding, NaN payload or guard");
  }
  std::cout << "PASS last-axis FP32 width=" << width << " transpose=" << transpose
            << " keep=" << keep << " rebind, overlap rejection and ordered folds\n";
}

void test_last(Context ctx, std::size_t rows, std::size_t width, bool keep, bool candidate) {
  // Offset both addresses by one float, retaining a guard on either side.
  constexpr auto guard = 0x42aa1234u;
  std::vector<float> host(rows * width + 2, 0.f);
  std::vector<std::uint32_t> expected(rows + 2, guard), actual(rows + 2, guard);
  for (std::size_t row = 0; row < rows; ++row) {
    float *p = host.data() + 1 + row * width;
    const auto half = width == 256 ? 128u : 512u;
    float result = 0;
    switch (row % 6) {
    case 0:
      // Pair the two large values before adding the unit at column 1.
      p[0] = 0x1p80f;
      p[half] = -0x1p80f;
      p[1] = 1.f;
      result = 1.f;
      break;
    case 1:
      // A sequential scan would retain the last unit, but the tree loses it.
      p[0] = 0x1p80f;
      p[1] = -0x1p80f;
      p[half] = 1.f;
      break;
    case 2:
      if (width > 1024) {
        p[0] = 0x1p80f;
        p[512] = -0x1p80f;
        p[1024] = 3.f;
        result = 3.f;
      }
      break;
    case 3:
      std::fill_n(p, width, -0.f);
      break;
    case 4: {
      const std::uint32_t first = 0x7fc01234, second = 0xff811234;
      std::memcpy(p, &first, sizeof(first));
      std::memcpy(p + 1, &second, sizeof(second));
      expected[1 + row] = second | 0x00400000u;
      continue;
    }
    default:
      result = static_cast<float>(row + 1);
      p[width - 1] = result;
    }
    std::memcpy(&expected[1 + row], &result, sizeof(result));
  }
  auto input = allocate(host.size() * sizeof(float)), output = allocate(actual.size() * sizeof(float));
  check(mcMemcpy(input.get(), host.data(), host.size() * sizeof(float), mcMemcpyHostToDevice));
  check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(float), mcMemcpyHostToDevice));
  Tensor x(static_cast<float *>(input.get()) + 1, {1, rows, width}, DataType::kFloat32, ctx.device);
  Tensor y(static_cast<float *>(output.get()) + 1, keep ? Tensor::Shape{1, rows, 1} : Tensor::Shape{1, rows},
           DataType::kFloat32, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? -1 : 2}, keep});
  if (candidate && plan.workspace_size_in_bytes() != 0)
    throw std::runtime_error("dense last-axis Sum unexpectedly requests workspace");
  auto scratch = allocate(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.get();
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
  plan.run(ctx, {x, y});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(float), mcMemcpyDeviceToHost));
  if (actual != expected) throw std::runtime_error("last-axis Sum order, NaN payload or guard");
  std::cout << "PASS last-axis FP32 rows=" << rows << " width=" << width
            << " workspace=" << ctx.workspace_size_in_bytes << '\n';
}

void test_transpose_boundary(Context ctx) {
  auto input = allocate(4097 * 258 * sizeof(float)), output = allocate(257 * sizeof(float));
  auto probe = [&](std::size_t rows, std::size_t width, Tensor::Stride pitch, DataType dtype, bool accept) {
    Tensor x(input.get(), {1, rows, width}, dtype, ctx.device, {pitch, 1, pitch});
    Tensor y(output.get(), {1, rows}, dtype, ctx.device);
    auto support = sdk::global_registry().can_prepare<contracts::Sum>(
        ctx, {x, y}, {std::vector<std::int64_t>{-1}, false});
    if (bool(support) != accept) throw std::runtime_error("transposed Sum boundary changed");
  };
  for (auto width : {255, 256, 257, 1151, 1152, 1153, 4095, 4096, 4097})
    probe(256, width, 256, DataType::kFloat32, width <= 256 || width == 1152 || width == 4096);
  for (auto width : {1152, 4096}) {
    probe(256, width, 257, DataType::kFloat32, false);
    probe(255, width, 255, DataType::kFloat32, false);
    probe(257, width, 257, DataType::kFloat32, false);
    probe(256, width, 256, DataType::kBFloat16, false);
    probe(256, width, 256, DataType::kFloat16, false);
  }
  auto columns = allocate(4097 * 4305 * sizeof(float));
  auto totals = allocate(4305 * sizeof(float));
  auto check_columns = [&](std::size_t n, std::size_t k, Tensor::Stride pitch, DataType type, bool want) {
    Tensor x(columns.get(), {n, k}, type, ctx.device, {1, pitch});
    Tensor y(totals.get(), {k}, type, ctx.device);
    auto support = sdk::global_registry().can_prepare<contracts::Sum>(
        ctx, {x, y}, {std::vector<std::int64_t>{0}, false});
    if (bool(support) != want) throw std::runtime_error("BF16 column boundary changed");
  };
  for (auto k : {1151, 1152, 1153, 4303, 4304, 4305})
    check_columns(4096, k, 4096, DataType::kBFloat16, k == 1152 || k == 4304);
  for (auto k : {1152, 4304}) {
    check_columns(4095, k, 4095, DataType::kBFloat16, false);
    check_columns(4097, k, 4097, DataType::kBFloat16, false);
    check_columns(4096, k, 4097, DataType::kBFloat16, false);
    check_columns(4096, k, 4096, DataType::kFloat16, false);
    check_columns(4096, k, 4096, DataType::kFloat32, false);
  }
  std::cout << "PASS transposed Sum width, pitch, row and dtype controls\n";
}

void test_boundaries(Context ctx) {
  auto input = allocate(514 * sizeof(float)), output = allocate(128 * sizeof(float));
  for (std::size_t width : {256, 257}) {
    Tensor x(input.get(), {width, 2}, DataType::kFloat32, ctx.device, {1, static_cast<Tensor::Stride>(width)});
    Tensor y(output.get(), {2}, DataType::kFloat32, ctx.device);
    auto support = sdk::global_registry().can_prepare<contracts::Sum>(
        ctx, {x, y}, {std::vector<std::int64_t>{0}, false});
    if (bool(support) != (width == 256)) throw std::runtime_error("pitched width boundary changed");
  }
  std::array<std::uint16_t, 384> values{};
  values.fill(0x3c00); // FP16 1
  check(mcMemcpy(input.get(), values.data(), sizeof(values), mcMemcpyHostToDevice));
  Tensor x(input.get(), {3, 16, 8}, DataType::kFloat16, ctx.device);
  Tensor y(output.get(), {16, 8}, DataType::kFloat16, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{0}, false});
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
  auto scratch = allocate(ctx.workspace_size_in_bytes);
  ctx.workspace = scratch.get();
  plan.run(ctx, {x, y});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  std::array<std::uint16_t, 128> actual{};
  check(mcMemcpy(actual.data(), output.get(), sizeof(actual), mcMemcpyDeviceToHost));
  if (!std::all_of(actual.begin(), actual.end(), [](auto v) { return v == 0x4200; }))
    throw std::runtime_error("FP16 fallback output");
  std::cout << "PASS width 256/257 boundary and FP16 fallback\n";
}

template <class T>
void test_four(Context ctx, std::size_t tokens, std::size_t cols, bool keep) {
  using Sum = contracts::Sum;
  constexpr auto dtype = sizeof(T) == 4 ? DataType::kFloat32 : DataType::kBFloat16;
  const auto inner = tokens * cols, count = 8 * inner;
  const Sum::Attrs attrs{std::vector<std::int64_t>{keep ? 2 : -3}, keep};
  const T guard = encode<T>(-77);
  std::vector<T> host(4 * count + 2, guard), after(host.size());
  std::vector<T> actual(count + 2, guard), expected(actual);
  auto input = allocate(host.size() * sizeof(T)), output = allocate(actual.size() * sizeof(T));
  auto x = [&](unsigned off) {
    return Tensor(static_cast<T *>(input.get()) + off, {1, 8, 4, tokens, cols}, dtype, ctx.device);
  };
  auto y = [&](void *ptr, unsigned off) {
    return Tensor(static_cast<T *>(ptr) + off, keep ? Tensor::Shape{1, 8, 1, tokens, cols}
                                                   : Tensor::Shape{1, 8, tokens, cols}, dtype, ctx.device);
  };
  auto plan = functional::prepare_sum(ctx, x(0), y(output.get(), 0), attrs, four);
  if (plan.provider_id() != four.provider_id || plan.workspace_size_in_bytes() || plan.capture_safe())
    throw std::runtime_error("unexpected four-way Sum plan");
  for (auto offset : {0u, 1u}) {
    try {
      plan.run(ctx, {x(0), y(input.get(), offset)});
      throw std::runtime_error("four-way Sum accepted overlap");
    } catch (const std::invalid_argument &) {
    }
  }

  Stream alternate;
  for (auto offset : {0u, 1u}) {
    if (offset) ctx.stream = alternate.value;
    std::fill(actual.begin(), actual.end(), guard);
    expected = actual;
    for (std::size_t i = 0; i < count; ++i) {
      auto *p = host.data() + offset + (i / inner) * 4 * inner + i % inner;
      // The even and odd pairs cancel independently before the final add.
      // A serial fold loses value. BF16 intermediate rounding loses the tie.
      const auto value = static_cast<float>(1 + (i + offset) % 47);
      const bool tie = i % 3 == 0;
      p[0] = encode<T>(tie ? 1.f : 0x1p80f);
      p[inner] = encode<T>(tie ? 1.f / 512 : value);
      p[2 * inner] = encode<T>(tie ? 1.f / 256 : -0x1p80f);
      p[3 * inner] = encode<T>(tie ? 0.f : 1.f);
      expected[i + offset] = encode<T>(tie ? (sizeof(T) == 4 ? 1.f + 3.f / 512 : 1.f + 1.f / 128)
                                            : value + 1.f);
    }
    check(mcMemcpy(input.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
    check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(T), mcMemcpyHostToDevice));
    plan.run(ctx, {x(offset), y(output.get(), offset)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
    check(mcMemcpy(after.data(), input.get(), host.size() * sizeof(T), mcMemcpyDeviceToHost));
    if (after != host || actual != expected) throw std::runtime_error("four-way Sum order, rounding or guard");
  }
}

// A packed column view and its row-major copy must use the same FP32
// mcDNN reduction. Also compare storage bits for NaN, ties and signed zero.
void test_packed_columns(Context ctx, std::size_t rows, std::size_t cols, bool keep, bool extended) {
  using Sum = contracts::Sum;
  using Word = std::uint16_t;
  constexpr auto dtype = DataType::kBFloat16;
  constexpr Word guard = 0x49ad;
  const auto n = rows * cols;
  const Policy packed{"metax.maca.sum.packed_columns"};
  const Policy dense{std::string("metax.mcdnn.sum:") + Sum::hash};
  const Sum::Attrs attrs{std::vector<std::int64_t>{keep ? -2 : 0}, keep};
  const auto &reg = sdk::global_registry();
  auto in = allocate((n + 2) * sizeof(Word)), copy = allocate(n * sizeof(Word));
  auto out = allocate((cols + 2) * sizeof(Word));
  auto view = [&](unsigned offset) {
    return Tensor(static_cast<Word *>(in.get()) + offset, {rows, cols}, dtype, ctx.device,
                  {1, static_cast<Tensor::Stride>(rows)});
  };
  const Tensor contiguous(copy.get(), {rows, cols}, dtype, ctx.device);
  const Tensor y(static_cast<Word *>(out.get()) + 1,
                 keep ? Tensor::Shape{1, cols} : Tensor::Shape{cols}, dtype, ctx.device);
  if (reg.can_prepare<Sum>(ctx, {contiguous, y}, attrs, packed) ||
      reg.can_prepare<Sum>(ctx, {view(0), y}, attrs, dense) ||
      bool(reg.can_prepare<Sum>(ctx, {view(0), y}, attrs)) != extended)
    throw std::runtime_error("packed column Sum changed a pinned ID or implicit domain");
  if (extended && reg.prepare<Sum>(ctx, {view(0), y}, attrs).provider_id() != packed.provider_id)
    throw std::runtime_error("packed column Sum extension not selected");

  auto baseline = reg.prepare<Sum>(ctx, {contiguous, y}, attrs, dense);
  // Same collapsed descriptor [1, rows, cols, 1] as the packed plan
  // after staging. The leading singleton keeps this control outside the
  // 2-D dense column specialization, which uses zero scratch.
  const Tensor ref_x(copy.get(), {1, rows, cols}, dtype, ctx.device);
  const Tensor ref_y(static_cast<Word *>(out.get()) + 1,
                     keep ? Tensor::Shape{1, 1, cols} : Tensor::Shape{1, cols}, dtype, ctx.device);
  const Sum::Attrs ref_attrs{std::vector<std::int64_t>{1}, keep};
  auto reference = reg.prepare<Sum>(ctx, {ref_x, ref_y}, ref_attrs, dense);
  auto plan = extended ? reg.prepare<Sum>(ctx, {view(0), y}, attrs)
                       : reg.prepare<Sum>(ctx, {view(0), y}, attrs, packed);
  const auto bytes = plan.workspace_size_in_bytes();
  const auto staging = n * sizeof(Word);
  const auto dense_bytes = baseline.workspace_size_in_bytes();
  const auto ref_bytes = reference.workspace_size_in_bytes();
  std::cout << "packed-control " << rows << " " << cols << " " << keep << " "
            << plan.provider_id() << " " << plan.capture_safe() << " "
            << bytes << " " << staging << " " << dense_bytes << " " << ref_bytes << std::endl;
  if (plan.provider_id() != packed.provider_id || plan.capture_safe())
    throw std::runtime_error("packed column Sum plan ID or capture");
  if (reference.provider_id() != dense.provider_id || reference.capture_safe() ||
      (dense_bytes != 0 && dense_bytes != ref_bytes))
    throw std::runtime_error("packed column Sum reference plan or scratch");
  if (bytes < staging || bytes - staging != ref_bytes)
    throw std::runtime_error("packed column Sum scratch size");
  auto space = allocate(bytes + 512);
  auto *base = static_cast<unsigned char *>(space.get());
  ctx.workspace = base + 256;
  ctx.workspace_size_in_bytes = bytes;
  auto bad = ctx;
  bad.stream = nullptr;
  if (plan.run_if_supported(bad, {view(0), y}, attrs))
    throw std::runtime_error("packed column Sum accepted a null stream");
  bad = ctx;
  --bad.workspace_size_in_bytes;
  if (plan.run_if_supported(bad, {view(0), y}, attrs))
    throw std::runtime_error("packed column Sum accepted insufficient workspace");
  for (auto ptr : {in.get(), out.get(), static_cast<void *>(base + 257)}) {
    bad = ctx;
    bad.workspace = ptr;
    try {
      plan.run(bad, {view(0), y});
      throw std::runtime_error("packed column Sum accepted overlapping or misaligned workspace");
    } catch (const std::invalid_argument &) {}
  }

  std::vector<Word> src(n + 2, guard), dest(n), after(n + 2);
  std::vector<Word> poison(cols + 2, guard), actual(cols + 2), expected(cols + 2);
  std::vector<unsigned char> scratch(bytes + 512, 0xa5);
  Stream alternate;
  for (unsigned offset : {0u, 1u}) {
    if (offset) ctx.stream = alternate.value;
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        Word value = encode<Word>(float(int((i * 173 + j * 23 + offset) % 251) - 125));
        if (j == 0) value = i == rows - 1 ? 0x3f80 : 0; // final partial tile
        if (j == 1) value = 0x8000;
        if (j == 2 && i == 17) value = 0x7fc3;
        if (j == 3 && i < 2) value = i ? 0xff80 : 0x7f80;
        if (j == 4) value = i == 0 ? 0x3f80 : i == 1 ? 0x3b80 : 0;
        dest[i * cols + j] = src[offset + j * rows + i] = value;
      }
    }
    check(mcMemcpy(in.get(), src.data(), src.size() * sizeof(Word), mcMemcpyHostToDevice));
    check(mcMemcpy(copy.get(), dest.data(), dest.size() * sizeof(Word), mcMemcpyHostToDevice));
    auto launch = [&](auto &op, const Tensor &x, const Tensor &target, auto &result) {
      check(mcMemcpy(out.get(), poison.data(), poison.size() * sizeof(Word), mcMemcpyHostToDevice));
      auto call = ctx;
      call.workspace_size_in_bytes = op.workspace_size_in_bytes();
      op.run(call, {x, target});
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      check(mcMemcpy(result.data(), out.get(), result.size() * sizeof(Word), mcMemcpyDeviceToHost));
    };
    launch(baseline, contiguous, y, expected);
    launch(reference, ref_x, ref_y, actual);
    if (expected != actual)
      throw std::runtime_error("dense column Sum differs from folded reference");
    check(mcMemcpy(base, scratch.data(), scratch.size(), mcMemcpyHostToDevice));
    launch(plan, view(offset), y, actual);
    check(mcMemcpy(after.data(), in.get(), after.size() * sizeof(Word), mcMemcpyDeviceToHost));
    check(mcMemcpy(scratch.data(), base, scratch.size(), mcMemcpyDeviceToHost));
    auto untouched = [](unsigned char value) { return value == 0xa5; };
    if (expected != actual || after != src || actual[1] != 0x3f80 ||
        actual.front() != guard || actual.back() != guard ||
        !std::all_of(scratch.begin(), scratch.begin() + 256, untouched) ||
        !std::all_of(scratch.end() - 256, scratch.end(), untouched))
      throw std::runtime_error("packed column Sum output, input or workspace guard");
  }
}

void test_packed_boundaries(Context ctx) {
  auto in = allocate(1026 * 4097 * sizeof(float)), out = allocate(4097 * sizeof(float));
  auto reject = [&](std::size_t rows, std::size_t cols, Tensor::Stride ld, DataType dtype) {
    Tensor x(in.get(), {rows, cols}, dtype, ctx.device, {1, ld});
    Tensor y(out.get(), {cols}, dtype, ctx.device);
    if (sdk::global_registry().can_prepare<contracts::Sum>(
            ctx, {x, y}, {std::vector<std::int64_t>{0}, false}, Policy{"metax.maca.sum.packed_columns"}))
      throw std::runtime_error("packed column Sum accepted an unqualified view");
  };
  for (auto rows : {577, 1025}) {
    for (auto cols : {1023, 1025, 4095, 4097}) reject(rows, cols, rows, DataType::kBFloat16);
    for (auto cols : {1024, 4096}) {
      for (auto n : {rows - 1, rows + 1}) reject(n, cols, n, DataType::kBFloat16);
      reject(rows, cols, rows + 1, DataType::kBFloat16);
      reject(rows, cols, rows, DataType::kFloat16);
      reject(rows, cols, rows, DataType::kFloat32);
    }
  }
}

void test_four_boundary(Context ctx) {
  using Sum = contracts::Sum;
  auto input = allocate(8 * 5 * 256 * sizeof(float)), output = allocate(8 * 256 * sizeof(float));
  const auto &registry = sdk::global_registry();
  auto reject = [&](std::size_t width, std::size_t inner, DataType dtype, bool transpose) {
    Tensor x(input.get(), {8, width, inner}, dtype, ctx.device,
             {static_cast<Tensor::Stride>(width * inner),
              static_cast<Tensor::Stride>(transpose ? 1 : inner),
              static_cast<Tensor::Stride>(transpose ? width : 1)});
    Tensor y(output.get(), {8, inner}, dtype, ctx.device);
    const Sum::Attrs attrs{std::vector<std::int64_t>{1}, false};
    if (registry.can_prepare<Sum>(ctx, {x, y}, attrs, four) ||
        !registry.can_prepare<Sum>(ctx, {x, y}, attrs))
      throw std::runtime_error("four-way Sum fallback changed");
  };
  reject(3, 128, DataType::kBFloat16, false);
  reject(5, 128, DataType::kFloat32, false);
  reject(4, 127, DataType::kFloat32, false);
  reject(4, 128, DataType::kFloat16, false);
  reject(4, 256, DataType::kBFloat16, true);
  std::cout << "PASS four-way Sum rebind, overlap, rounding, guards and fallbacks\n";
}

// Compare the explicitly selected wave tree with the unchanged mcDNN default.
// Exercise two offsets, streams and keepdim forms, plus untouched storage guards.
void test_last128(Context ctx, std::size_t tokens, std::size_t heads, bool keep) {
  using Sum = contracts::Sum;
  using Word = std::uint32_t;
  constexpr auto dtype = DataType::kFloat32;
  constexpr Word guard = 0x42aa1234u;
  const auto rows = tokens * heads;
  const Policy wave{"metax.maca.sum.last128"};
  const Sum::Attrs attrs{std::vector<std::int64_t>{keep ? -1 : 3}, keep};
  const auto &reg = sdk::global_registry();
  Stream alternate;
  std::vector<Word> host(rows * 128 + 2, guard), after(host.size());
  std::vector<Word> poison(rows + 2, guard), baseline(poison), actual(poison);
  auto in = allocate(host.size() * sizeof(Word)), out = allocate(poison.size() * sizeof(Word));
  auto x = [&](unsigned offset) {
    return Tensor(static_cast<Word *>(in.get()) + offset, {1, tokens, heads, 128}, dtype, ctx.device);
  };
  const Tensor y(static_cast<Word *>(out.get()) + 1,
                 keep ? Tensor::Shape{1, tokens, heads, 1} : Tensor::Shape{1, tokens, heads}, dtype, ctx.device);
  auto ref = reg.prepare_fixed<Sum>(ctx, {x(0), y}, attrs);
  auto candidate = reg.prepare<Sum>(ctx, {x(0), y}, attrs, wave);
  if (ref.provider_id() != std::string("metax.mcdnn.sum:") + Sum::hash ||
      reg.prepare<Sum>(ctx, {x(0), y}, attrs).provider_id() != ref.provider_id() ||
      reg.prepare_for<Sum>(ctx, {x(0), y}, attrs, sdk::Use::Cached).provider_id() != ref.provider_id() ||
      candidate.provider_id() != wave.provider_id || candidate.workspace_size_in_bytes() ||
      candidate.capture_safe())
    throw std::runtime_error("last128 default, policy or workspace");
  const auto bytes = ref.workspace_size_in_bytes();
  auto scratch = allocate(bytes);
  for (unsigned offset : {0u, 1u}) {
    if (offset) ctx.stream = alternate.value;
    std::fill(host.begin(), host.end(), guard);
    for (std::size_t i = 0; i < rows; ++i) {
      auto *p = host.data() + offset + 128 * i;
      for (unsigned j = 0; j < 128; ++j) {
        const Word v = static_cast<Word>(i * 211 + j * 139 + offset) * 2654435761u;
        p[j] = (v & 0x807fffffu) | ((100u + v % 50u) << 23);
      }
      switch (i % 8) {
      case 0: std::fill_n(p, 128, 0x80000000u); break;
      case 1: p[0] = 0x7fc00123u; p[64] = 0xff800011u; break;
      case 2: p[0] = 0x7f800000u; p[1] = 0xff800000u; break;
      case 3:
        std::fill_n(p, 128, 0u);
        p[0] = 0x67800000u; p[64] = 0xe7800000u; p[1] = 0x3f800000u;
        break;
      case 4:
        std::fill_n(p, 128, 0u);
        p[0] = 0x3f800000u; p[64] = 0x33800000u; p[127] = 0x33800000u;
        break;
      case 5: // Nonnegative magnitudes, as in normalization statistics.
        for (unsigned j = 0; j < 128; ++j) p[j] &= 0x7fffffffu;
        break;
      case 6:
        std::fill_n(p, 128, 0u);
        p[0] = 1; p[1] = 0x007fffffu;
        break;
      }
    }
    check(mcMemcpy(in.get(), host.data(), host.size() * sizeof(Word), mcMemcpyHostToDevice));
    auto run = [&](auto &plan, std::vector<Word> &dst, void *space, std::size_t size) {
      check(mcMemcpy(out.get(), poison.data(), poison.size() * sizeof(Word), mcMemcpyHostToDevice));
      ctx.workspace = space;
      ctx.workspace_size_in_bytes = size;
      plan.run(ctx, {x(offset), y});
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      check(mcMemcpy(dst.data(), out.get(), dst.size() * sizeof(Word), mcMemcpyDeviceToHost));
      check(mcMemcpy(after.data(), in.get(), host.size() * sizeof(Word), mcMemcpyDeviceToHost));
      if (host != after || dst.front() != guard || dst.back() != guard)
        throw std::runtime_error("last128 input or output guard");
    };
    run(ref, baseline, scratch.get(), bytes);
    run(candidate, actual, nullptr, 0);
    if (baseline != actual) throw std::runtime_error("last128 mcDNN bit mismatch");
  }
}

void test_last128_boundaries(Context ctx) {
  using Sum = contracts::Sum;
  const Policy wave{"metax.maca.sum.last128"};
  const auto &reg = sdk::global_registry();
  auto in = allocate(32769u * 129 * sizeof(float)), out = allocate(32769u * sizeof(float));
  auto accepted = [&](std::size_t rows, std::size_t width, DataType type, bool flip = false) {
    Tensor x(in.get(), flip ? Tensor::Shape{width, rows} : Tensor::Shape{rows, width}, type, ctx.device);
    Tensor y(out.get(), {rows}, type, ctx.device);
    return bool(reg.can_prepare<Sum>(ctx, {x, y}, {std::vector<std::int64_t>{flip ? 0 : -1}, false}, wave));
  };
  const auto fp = DataType::kFloat32;
  if (accepted(255, 128, fp) || accepted(32769, 128, fp) || accepted(512, 127, fp) ||
      accepted(512, 129, fp) || accepted(512, 128, DataType::kBFloat16) ||
      accepted(512, 128, fp, true) || !accepted(256, 128, fp) || !accepted(32768, 128, fp))
    throw std::runtime_error("last128 geometry, axis or dtype admission");
  // A head-major view can have unit last stride. The strided default
  // accumulates sequentially and must never use the dense tree.
  const Tensor head(in.get(), {1, 288, 8, 128}, fp, ctx.device, {294912, 128, 36864, 1});
  const Tensor y(out.get(), {1, 288, 8}, fp, ctx.device);
  const Sum::Attrs last{std::vector<std::int64_t>{-1}, false};
  if (reg.can_prepare<Sum>(ctx, {head, y}, last, wave) ||
      !reg.can_prepare<Sum>(ctx, {head, y}, last))
    throw std::runtime_error("last128 changed strided default");
  const Tensor dense(in.get(), {1, 288, 8, 128}, fp, ctx.device);
  auto candidate = reg.prepare<Sum>(ctx, {dense, y}, last, wave);
  auto reject_rebind = [&](const Tensor &output) {
    try { candidate.run(ctx, {dense, output}); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("last128 invalid rebind accepted");
  };
  for (auto offset : {0u, 288u * 8 * 128 - 1})
    reject_rebind(Tensor(static_cast<float *>(in.get()) + offset, {1, 288, 8}, fp, ctx.device));
  ctx.stream = nullptr;
  reject_rebind(y);
  if (accepted(512, 128, fp)) throw std::runtime_error("last128 accepted a null stream");
}

template <class T> void cases(Context ctx, bool check_workspace) {
  for (auto t : {316, 330, 360, 362, 324, 327})
    run_pairs<T>(ctx, t, true, check_workspace);
  run_pairs<T>(ctx, 1, false, check_workspace);
  for (auto t : {136, 142, 224, 249, 140, 262, 143, 147})
    run<T>(ctx, t, 3, 128, true, false, true, check_workspace);
  run<T>(ctx, 1, 3, 128, false, false, false, check_workspace);
  run<T>(ctx, 5, 3, 128, false, true, false);
  run<T>(ctx, 5, 2, 128, true, false, false);
  run<T>(ctx, 5, 4, 128, false, false, false);
  run<T>(ctx, 5, 3, 127, true, false, false);
  run<T>(ctx, 5, 3, 129, true, false, false);
}
} // namespace

int main(int argc, char **argv) {
  try {
    const int ordinal = argc > 1 ? std::stoi(argv[1]) : 0;
    check(mcSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kMetax, ordinal));
    ctx.stream = stream.value;
    if (argc == 3 && std::string(argv[2]) == "--last128") {
      test_last128_boundaries(ctx);
      test_last128(ctx, 256, 1, false);
      test_last128(ctx, 1024, 32, true);
      for (auto tokens : {288, 331, 564})
        for (auto heads : {8, 32})
          for (bool keep : {true, false}) test_last128(ctx, tokens, heads, keep);
      std::cout << "PASS last128 FP32 mcDNN bits, guards, streams and boundaries\n";
      return 0;
    }
    if (argc > 2 && (std::string(argv[2]) == "--dense-tail" ||
                     std::string(argv[2]) == "--dense-tail-reference")) {
      for (auto cols : {1024u, 4096u})
        test_dense_tail(ctx, cols, std::string(argv[2]) == "--dense-tail");
      return 0;
    }
    if (argc == 3 && std::string(argv[2]) == "--dense-edges") {
      for (auto cols : {1024u, 4096u}) {
        for (auto rows : {575u, 576u, 577u, 825u, 1024u, 1025u, 1026u})
          test_dense_edges(ctx, rows, cols, rows >= 576 && rows <= 1025);
        for (auto width : {cols - 1, cols + 1}) test_dense_edges(ctx, 577, width, false);
      }
      std::cout << "PASS dense edge and fallback comparisons\n";
      return 0;
    }
    const bool check_workspace = argc < 3 || std::string(argv[2]) != "--baseline";
    cases<std::uint16_t>(ctx, check_workspace);
    cases<float>(ctx, check_workspace);
    test_boundaries(ctx);
    for (auto width : {1151, 1152, 4304, 4305})
      test_columns(ctx, width, width != 1152, check_workspace);
    test_last(ctx, 256, 1152, false, check_workspace);
    test_last(ctx, 407, 2560, false, check_workspace);
    test_last(ctx, 3256, 256, true, check_workspace);
    test_last(ctx, 257, 4096, true, check_workspace);
    if (check_workspace) {
      test_four_boundary(ctx);
      test_packed_boundaries(ctx);
      const bool extended = argc > 2 && std::string(argv[2]) == "--packed-columns";
      for (auto rows : {577, 1025})
        for (auto cols : {1024, 4096})
          for (bool keep : {false, true}) test_packed_columns(ctx, rows, cols, keep, extended);
      std::cout << "PASS packed BF16 column Sum, workspace and rebind\n";
      for (auto tokens : {315, 390}) {
        test_four<std::uint16_t>(ctx, tokens, 128, true);
        test_four<float>(ctx, tokens, 128, false);
      }
      test_four<std::uint16_t>(ctx, 1, 257, false);
      test_four<float>(ctx, 3, 131, true);
      test_last_rebind(ctx);
      for (auto width : {1152, 4096})
        for (auto keep : {true, false}) test_last_rebind(ctx, width, true, keep);
      for (auto width : {1152, 4304})
        for (auto keep : {true, false}) test_columns(ctx, width, keep, true, true);
      test_transpose_boundary(ctx);
    }
    if (check_workspace) {
      test_streams<false>(ctx);
      test_streams<true>(ctx);
    }
    std::cout << "PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
