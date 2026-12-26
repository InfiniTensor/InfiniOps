#include <infini/ops/contracts/bool_and.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"
#include <iostream>

namespace {
unsigned launches = 0;
const void *kernel = nullptr;
bool change_id = false;
bool invalid_grid = false;
} // namespace

extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t ctx, unsigned long long *id) {
  const auto status = __real_mcCtxGetId(ctx, id);
  if (change_id && status == mcSuccess) ++*id;
  return status;
}

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  kernel = fn;
  if (invalid_grid) block.x = 0;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::BoolAnd;
using Byte = unsigned char;

void exercise(const sdk::Registry &registry, const Context &ctx) {
  // Both operands use the same storage. Width 33 shares its middle column.
  const void *packed = nullptr, *scalar = nullptr;
  Stream second;
  for (unsigned width : {4096, 33, 1, 17}) {
    const unsigned rows = 19, columns = width - width / 2;
    const Tensor::Shape shape{1, 1, rows, columns};
    std::vector<float> data((rows * width + 15) / 4), guard(data.size(), -1.f);
    auto *input = reinterpret_cast<Byte *>(data.data());
    for (std::size_t i = 0; i < data.size() * sizeof(float); ++i)
      input[i] = (i * 37 % 127) < 93;
    Buffer source(data);
    const auto view = [&](unsigned offset, bool broadcast = false) {
      return Tensor(static_cast<Byte *>(source.storage.get()) + offset, shape, DataType::kBool,
                    ctx.device, {0, 0, std::ptrdiff_t(width), broadcast ? 0 : 1});
    };
    const auto output = [&](Buffer &dst, unsigned offset) {
      return Tensor(static_cast<Byte *>(dst.storage.get()) + offset, shape, DataType::kBool,
                    ctx.device);
    };
    for (bool broadcast : {false, true}) {
      Buffer initial(guard);
      const auto a = view(0, broadcast), b = view(width / 2), y = output(initial, 0);
      auto plan = registry.prepare<Op>(ctx, {a, b, y}, {});
      require(plan.provider_id() == std::string("metax.maca.bool_and:") + Op::hash &&
              !plan.workspace_size_in_bytes(), "unexpected BoolAnd plan");
      auto other = ctx;
      other.stream = second.value;
      launches = 0;
      change_id = true;
      require(!plan.run_if_supported(other, {a, b, y}, {}), "context id change accepted");
      change_id = false;
      require(!plan.run_if_supported(Context(ctx.device), {a, b, y}, {}) &&
              !plan.run_if_supported(ctx, {a, b, a}, {}) && !launches, "invalid binding accepted");

      for (unsigned binding : {0, 1, 2, 3, 0}) {
        const unsigned left = binding == 1, right = binding == 2, dst = binding == 3;
        Buffer result(guard);
        auto expected = guard;
        auto *bytes = reinterpret_cast<Byte *>(expected.data());
        for (unsigned row = 0; row < rows; ++row)
          for (unsigned j = 0; j < columns; ++j) {
            const auto i = row * width;
            bytes[dst + row * columns + j] =
                input[i + left + (broadcast ? 0 : j)] && input[i + width / 2 + right + j];
          }

        const Op::Args args{view(left, broadcast), view(width / 2 + right), output(result, dst)};
        const auto before = launches;
        plan.run(other, args);
        check(mcStreamSynchronize(second.value));
        require(launches == before + 1 && result.matches(expected), "BoolAnd result or guard");
        if (broadcast) {
          require(kernel != packed && kernel != scalar, "last-axis broadcast missed fallback");
        } else if (width == 4096 && binding == 0) {
          if (!packed) packed = kernel;
          require(kernel == packed, "aligned binding missed packed path");
        } else {
          if (!scalar) scalar = kernel;
          require(kernel == scalar && kernel != packed, "expected scalar row path");
        }
      }
      invalid_grid = true;
      const auto before = launches;
      for (int i = 0; i < 2; ++i) {
        try {
          plan.run(ctx, {a, b, y});
          throw std::logic_error("failed launch or pending error ignored");
        } catch (const std::runtime_error &) {}
      }
      invalid_grid = false;
      require(launches == before + 1, "retried failed launch");
      require(mcGetLastError() != mcSuccess, "lost launch error");
      require(initial.matches(guard), "invalid launch changed output");
      plan.run(ctx, {a, b, y});
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      require(launches == before + 2, "failed to recover");
    }
    require(source.matches(data), "input changed");
  }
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
  exercise(registry, ctx);
  std::cout << "PASS MetaX BoolAnd, row views, rebinding, fallback and launch errors\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
