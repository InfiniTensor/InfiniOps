#include <infini/ops/contracts/mul.h>
#include <infini/ops/local_providers.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using Mul = contracts::Mul;
constexpr unsigned count_values = 4096;

void check(mcError_t status) {
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

unsigned launches = 0;
bool fail_launch = false, stale = false;
mcError_t launch_status = mcSuccess;
} // namespace

extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t ctx, unsigned long long *id) {
  const auto status = __real_mcCtxGetId(ctx, id);
  if (stale && status == mcSuccess) *id ^= 1;
  return status;
}

// Only the test executable links with --wrap. Make MACA reject a real
// submission, without mocking the status or touching the SDK.
extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  if (fail_launch) block.x = 0;
  launch_status = __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
  return launch_status;
}

namespace {
void test_launch(const sdk::Registry &registry, const Context &ctx, const Mul::Args &args) {
  auto plan = registry.prepare<Mul>(ctx, args, {});
  check(mcGetLastError());
  launches = 0;
  fail_launch = true;
  bool threw = false, accepted = false;
  try {
    accepted = plan.run_if_supported(ctx, args, {});
  } catch (const std::runtime_error &error) {
    threw = true;
    std::cout << "exception=" << error.what() << '\n';
  }
  fail_launch = false;
  const auto pending = mcPeekAtLastError();
  bool refused = false;
  try {
    plan.run(ctx, args);
  } catch (const std::runtime_error &) {
    refused = true;
  }
  require(refused && launches == 1 && mcGetLastError() == pending, "pending error replayed");

  std::cout << "launches=" << launches << " MACA=" << int(launch_status)
            << " pending=" << int(pending) << " accepted=" << accepted << " threw=" << threw << '\n';
  require(launches == 1 && launch_status != mcSuccess, "expected exactly one rejected launch");
  require(threw && !accepted, "run_if_supported did not propagate launch failure");
  require(pending == launch_status, "provider consumed or changed the launch error");
  std::array<float, count_values> result{};
  check(mcMemcpy(result.data(), args.out.data(), sizeof(result), mcMemcpyDeviceToHost));
  for (auto v : result) require(v == -7, "failed launch wrote output");
  require(plan.run_if_supported(ctx, args, {}), "recovery failed");
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  check(mcMemcpy(result.data(), args.out.data(), sizeof(result), mcMemcpyDeviceToHost));
  for (auto v : result) require(v == 4, "recovery output");
}

void test_context(const sdk::Registry &registry, const Context &ctx, const Mul::Args &args) {
  auto plan = registry.prepare<Mul>(ctx, args, {});
  const auto ids = registry.provider_ids<Mul>();
  require(ids.size() == 3, "expected all three MetaX Mul implementations");
  std::vector<sdk::Plan<Mul>> plans;
  for (const auto &id : ids)
    plans.emplace_back(registry.prepare<Mul>(ctx, args, {}, {id}));
  auto reject = [&](const Context &c, const Mul::Args &a) {
    for (auto &prepared : plans) {
      bool denied = false;
      try {
        prepared.validate_execution(c, a);
      } catch (const std::invalid_argument &) {
        denied = true;
      }
      require(denied && !prepared.run_if_supported(c, a, {}), "foreign context accepted");
    }
  };
  stale = true;
  reject(ctx, args);
  stale = false;
  mcCtx_t original{}, other{}, popped{}, active{}, owner{};
  mcDevice_t device{};
  check(mcCtxGetCurrent(&original));
  check(mcDeviceGet(&device, 0));
  check(mcCtxCreate(&other, 0, device));
  mcStream_t stream{};
  check(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
  float *storage{};
  check(mcMalloc(&storage, 2 * count_values * sizeof(float)));
  Context local = ctx;
  local.stream = stream;
  Tensor x(storage, {16, 256}, DataType::kFloat32, ctx.device);
  Tensor z(storage + count_values, {16, 256}, DataType::kFloat32, ctx.device);
  reject(local, {x, x, z});
  check(mcFree(storage));
  require(!launches, "unexpected launch during owner check");
  std::cout << "stale ID and different active context rejected on all paths\n";
  check(mcCtxPopCurrent(&popped));
  check(mcCtxGetCurrent(&active));
  check(mcStreamGetCtx(stream, &owner));
  require(active && active == original && popped == other && other != active && owner == other,
          "foreign stream setup");
  Context foreign = ctx;
  foreign.stream = stream;
  launches = 0;
  const bool eligible = bool(registry.can_prepare<Mul>(foreign, args, {}));
  std::cout << "foreign owner verified, can_prepare=" << eligible << '\n';
  // Avoid submitting a kernel in the wrong context on an unfixed provider.
  bool denied = false;
  try {
    (void)registry.prepare<Mul>(foreign, args, {});
  } catch (const std::invalid_argument &) {
    denied = true;
  }
  for (const auto &id : ids) {
    std::cout << "checking " << id << '\n';
    require(!registry.can_prepare<Mul>(foreign, args, {}, {id}), "provider accepted foreign stream");
  }
  const bool rejected = !eligible && denied &&
                        !plan.run_if_supported(foreign, args, {});
  check(mcCtxPushCurrent(other));
  check(mcStreamDestroy(stream));
  check(mcCtxPopCurrent(&popped));
  check(mcCtxDestroy(other));
  std::cout << "rejected=" << rejected << " launches=" << launches << '\n';
  require(rejected && !launches, "foreign stream accepted");
  require(plan.run_if_supported(ctx, args, {}), "valid stream rejected after bad binding");
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  auto default_ctx = ctx;
  default_ctx.stream = nullptr;
  require(plan.run_if_supported(default_ctx, args, {}), "default stream rejected");
  check(mcStreamSynchronize(nullptr));
}
} // namespace

int main(int argc, char **argv) {
  try {
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1 && argc == 2, "isolate one device and select a test");
    check(mcSetDevice(0));
    const std::string mode = argv[1];
    Context ctx{Device(Device::Type::kMetax, 0)};
    mcStream_t stream{};
    check(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
    ctx.stream = stream;
    sdk::Registry local;
    sdk::register_local_providers(local);
    local.freeze();
    std::array<float, 2 * count_values> host;
    std::fill_n(host.begin(), count_values, 2);
    std::fill_n(host.begin() + count_values, count_values, -7);
    float *data{};
    check(mcMalloc(&data, sizeof(host)));
    check(mcMemcpy(data, host.data(), sizeof(host), mcMemcpyHostToDevice));
    Tensor a(data, {16, 256}, DataType::kFloat32, ctx.device);
    Tensor b(data, {16, 256}, DataType::kFloat32, ctx.device, {1, 16});
    Tensor out(data + count_values, {16, 256}, DataType::kFloat32, ctx.device);
    Tensor scale(data, {16, 1}, DataType::kFloat32, ctx.device);
    Mul::Args args{a, mode == "fallback" ? b : mode == "rows" ? scale : a, out};
    if (mode == "foreign")
      test_context(local, ctx, args);
    else
      test_launch(local, ctx, args);
    check(mcStreamDestroy(stream));
    check(mcFree(data));
    std::cout << "PASS " << mode << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
