#include <infini/ops/contracts/is_inf.h>
#include <infini/ops/contracts/where_tensor.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
bool change_id = false;
bool invalid_grid = false;
unsigned launches = 0;
unsigned blocks = 0;
mcError_t last_launch = mcSuccess;
} // namespace

// Simulate handle reuse and induce a real invalid launch without modifying the provider.
extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t context, unsigned long long *id) {
  const auto status = __real_mcCtxGetId(context, id);
  if (change_id && status == mcSuccess) ++*id;
  return status;
}

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  blocks = grid.x;
  if (invalid_grid) block.x = 0;
  last_launch = __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
  return last_launch;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Inf = contracts::IsInf;
using Where = contracts::WhereTensor;

template <class Plan, class Args>
void check_errors(Plan &plan, const Context &ctx, const Args &args, unsigned expected_blocks) {
  launches = 0;
  invalid_grid = true;
  auto expect_error = [&] {
    try {
      plan.run_if_supported(ctx, args, {});
    } catch (const std::runtime_error &) {
      return;
    }
    throw std::runtime_error("MACA launch error lost");
  };
  expect_error();
  invalid_grid = false;
  require(launches == 1 && blocks == expected_blocks && last_launch != mcSuccess,
          "wrong route or retried a failed launch");
  expect_error();
  require(launches == 1 && mcGetLastError() == last_launch, "pending error lost or resubmitted");
  plan.run(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(launches == 2 && last_launch == mcSuccess, "launch recovery");
}

void contexts(const sdk::Registry &registry, const Context &ctx) {
  const Tensor::Shape shape{16, 4096};
  const std::vector<float> data(16 * 4096 + 4, 0.f);
  auto views = [&](Buffer &src, Buffer &dst, Buffer &flags, unsigned offset) {
    const Tensor x(static_cast<float *>(src.storage.get()) + offset, shape, DataType::kFloat32,
                   ctx.device);
    const Tensor y(dst.storage.get(), shape, DataType::kFloat32, ctx.device);
    const Tensor m(flags.storage.get(), shape, DataType::kBool, ctx.device, {1, 0});
    const Tensor p(flags.storage.get(), shape, DataType::kBool, ctx.device);
    return std::pair{Inf::Args{x, p}, Where::Args{x, x, m, y}};
  };
  Buffer a(data), b(data), c(data);
  auto initial = views(a, b, c, 0);
  auto ip = registry.prepare<Inf>(ctx, initial.first, {});
  auto wp = registry.prepare<Where>(ctx, initial.second, {});
  auto reject = [&](const Context &other, const auto &args) {
    const auto before = launches;
    require(!ip.run_if_supported(other, args.first, {}) &&
            !wp.run_if_supported(other, args.second, {}) && launches == before,
            "submitted an invalid binding");
  };

  mcCtx_t active{}, foreign{}, popped{};
  mcDevice_t device{};
  check(mcCtxGetCurrent(&active));
  check(mcDeviceGet(&device, 0));
  check(mcCtxCreate(&foreign, 0, device));
  require(active && foreign && active != foreign, "second MACA context");
  {
    Stream stream;
    auto other = ctx;
    other.stream = stream.value;
    Buffer x(data), y(data), z(data);
    auto fresh = views(x, y, z, 0);
    require(registry.can_prepare<Inf>(other, fresh.first, {}) &&
            registry.can_prepare<Where>(other, fresh.second, {}), "invalid second context fixture");
    reject(other, fresh);
    reject(other, views(x, y, z, 1));
    check(mcCtxPopCurrent(&popped));
    require(popped == foreign, "context restoration");
    reject(other, initial);
    check(mcCtxPushCurrent(foreign));
  }
  check(mcCtxPopCurrent(&popped));
  check(mcCtxDestroy(foreign));

  auto other = ctx;
  other.stream = nullptr;
  reject(other, initial);
  Stream second;
  other.stream = second.value;
  Buffer x(data), y(data), z(data);
  auto fresh = views(x, y, z, 0);
  change_id = true;
  reject(other, fresh);
  change_id = false;
  ip.run(other, fresh.first);
  wp.run(other, fresh.second);
  check(mcStreamSynchronize(second.value));
  std::cout << "PASS A1 to A2, reject B/B1, A/B1, null stream and simulated context ID change\n";

  for (unsigned offset : {0, 1}) {
    const auto args = views(x, y, z, offset);
    check_errors(ip, other, args.first, offset ? 256 : 64);
    check_errors(wp, other, args.second, offset ? 256 : 16);
  }
  std::cout << "PASS packed and fallback launch failure, pending error, no retry and recovery\n";
}

// One odd-width mask per sequence, repeated across heads. Reuse the plan
// with a different stream, an inverted mask and independently shifted buffers.
void short_rows(const sdk::Registry &registry, const Context &ctx) {
  constexpr std::size_t width = 577, heads = 4, rows = heads * width, count = rows * width;
  const Tensor::Shape shape{1, heads, width, width};
  constexpr std::uint32_t bits[] = {0x7f800000, 0xff800000, 0x7f800001, 0xffc0abcd,
                                    0, 0x80000000, 1, 0x7f7fffff};
  std::vector<float> data(count + 4), guard(count + 4, -13.f);
  for (std::size_t i = 0; i < data.size(); ++i) {
    if (i % 17 < 8)
      std::memcpy(&data[i], &bits[i % 17], sizeof(float));
    else
      data[i] = static_cast<float>(i);
  }
  Buffer input(data), initial(guard);
  auto dense = [&](Buffer &b, unsigned offset) {
    return Tensor(static_cast<float *>(b.storage.get()) + offset, shape, DataType::kFloat32,
                  ctx.device);
  };
  const Tensor scalar(static_cast<float *>(input.storage.get()) + 2, shape, DataType::kFloat32,
                      ctx.device, {0, 0, 0, 0});
  auto mask = [&](Buffer &b) {
    return Tensor(b.storage.get(), shape, DataType::kBool, ctx.device, {0, 0, 1, 0});
  };
  std::vector<float> flags((width + 3) / 4, 0.f);
  Buffer first(flags);
  auto plan = registry.prepare<Where>(ctx, {scalar, dense(input, 0), mask(first), dense(initial, 0)}, {});
  Stream second;
  for (unsigned pass = 0; pass < 4; ++pass) {
    auto current = ctx;
    if (pass & 1) current.stream = second.value;
    const unsigned src = pass == 1, dst = pass == 2;
    auto *bytes = reinterpret_cast<unsigned char *>(flags.data());
    for (std::size_t r = 0; r < width; ++r) bytes[r] = (r + pass) % 2;
    Buffer predicate(flags), out(guard);
    const auto x = dense(input, src);
    const auto m = mask(predicate);
    const auto before = launches;
    require(!plan.run_if_supported(current, {scalar, x, m, dense(input, 0)}, {}) &&
                launches == before, "WhereTensor accepted overlapping output");
    plan.run(current, {scalar, x, m, dense(out, dst)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(current.stream)));
    require(launches == before + 1 && blocks == rows, "short row kernel not selected");
    auto expected = guard;
    for (std::size_t i = 0; i < count; ++i) {
      const auto index = bytes[(i / width) % width] ? 2 : src + i;
      std::memcpy(&expected[dst + i], &data[index], sizeof(float));
    }
    require(out.matches(expected) && input.matches(data) && predicate.matches(flags),
            "odd-width row selection or input storage mismatch");
  }
  // A square transpose has the same dimensions but requires generic indexing.
  const Tensor transposed(input.storage.get(), shape, DataType::kFloat32, ctx.device,
                          {0, width * width, 1, width});
  Buffer predicate(flags), out(guard);
  const Where::Args args{scalar, transposed, mask(predicate), dense(out, 0)};
  const auto before = launches;
  registry.prepare<Where>(ctx, args, {}).run(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(launches == before + 1 && blocks == (count + 255) / 256, "transpose did not fall back");
  auto expected = guard;
  const auto *bytes = reinterpret_cast<const unsigned char *>(flags.data());
  for (std::size_t i = 0; i < count; ++i) {
    const auto row = (i / width) % width;
    const auto offset = (i / (width * width)) * width * width + (i % width) * width + row;
    std::memcpy(&expected[i], &data[bytes[row] ? 2 : offset], sizeof(float));
  }
  require(out.matches(expected) && input.matches(data) && predicate.matches(flags),
          "transposed WhereTensor mismatch");
  require(initial.matches(guard) && first.matches(std::vector<float>(flags.size(), 0.f)),
          "WhereTensor accessed stale bindings");
}

void exercise(const sdk::Registry &registry, const Context &ctx) {
  constexpr std::size_t width = 4096, rows = 8, count = 2 * rows * width;
  const Tensor::Shape shape{1, 2, rows, width};
  constexpr std::uint32_t bits[] = {0x7f800000, 0xff800000, 0x7f800001, 0xffc0abcd,
                                    0, 0x80000000, 1, 0x7f7fffff};
  std::vector<float> data(count + 4), initial(count + 4, -13.f);
  for (std::size_t i = 0; i < data.size(); ++i)
    std::memcpy(&data[i], &bits[i % 8], sizeof(float));
  const std::uint8_t flags[rows] = {0, 1, 1, 0, 1, 0, 0, 1};
  std::vector<float> packed(rows / sizeof(float));
  std::memcpy(packed.data(), flags, rows);
  Buffer input(data), mask(packed), output(initial), predicate(initial);
  const auto fp = DataType::kFloat32, boolean = DataType::kBool;
  const auto dense = [&](Buffer &b, unsigned offset) {
    return Tensor(static_cast<float *>(b.storage.get()) + offset, shape, fp, ctx.device);
  };
  const auto result = [&](unsigned offset) {
    return Tensor(static_cast<unsigned char *>(predicate.storage.get()) + offset, shape,
                  boolean, ctx.device);
  };
  const Tensor scalar(static_cast<float *>(input.storage.get()) + 2, shape, fp, ctx.device,
                      {0, 0, 0, 0});
  const Tensor flags_view(mask.storage.get(), shape, boolean, ctx.device, {0, 0, 1, 0});
  auto inf = registry.prepare<Inf>(ctx, {dense(input, 0), result(0)}, {});
  auto where = registry.prepare<Where>(
      ctx, {scalar, dense(input, 0), flags_view, dense(output, 0)}, {});
  require(!inf.workspace_size_in_bytes() && !where.workspace_size_in_bytes(), "workspace");
  // Rebind one address at a time across the packed path's alignment boundary.
  for (auto offsets : {std::pair{0u, 0u}, {1u, 0u}, {0u, 1u}, {0u, 0u}}) {
    auto [src, dst] = offsets;
    Buffer selected(initial);
    const auto x = dense(input, src);
    inf.run(ctx, {x, result(dst)});
    where.run(ctx, {scalar, x, flags_view, dense(selected, dst)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    auto classified = predicate.read();
    const auto *bytes = reinterpret_cast<const unsigned char *>(classified.data());
    auto expected = initial;
    for (std::size_t i = 0; i < count; ++i) {
      require(bytes[dst + i] == std::isinf(double(data[src + i])), "IsInf mismatch");
      const auto index = flags[(i / width) % rows] ? 2 : src + i;
      std::memcpy(&expected[dst + i], &data[index], sizeof(float));
    }
    require(selected.matches(expected), "WhereTensor storage mismatch");
  }
  require(input.matches(data) && mask.matches(packed) && output.matches(initial),
          "input or preparation-only output modified");
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  const Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  contexts(registry, ctx);
  exercise(registry, ctx);
  short_rows(registry, ctx);
  std::cout << "PASS MetaX mask rebinding\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
