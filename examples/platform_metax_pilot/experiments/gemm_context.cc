#include <infini/ops/contracts/gemm.h>
#include <mcblas/mcblas.h>
#include <mcr/mc_runtime.h>

#include <array>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Matrix = std::array<float, 4>;
using Contract = contracts::Gemm;

constexpr Matrix left{1, 2, 3, 4};
constexpr Matrix right{5, 6, 7, 8};
constexpr Matrix sentinel{-1, -2, -3, -4};
constexpr Matrix expected{19, 22, 43, 50};
const Device device(Device::Type::kMetax, 7);

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void checked(mcError_t status) {
  require(status == mcSuccess, mcGetErrorString(status));
}

void checked(mcblasStatus_t status) {
  if (status != MCBLAS_STATUS_SUCCESS)
    throw std::runtime_error("mcBLAS status " + std::to_string(status));
}

class Fixture {
public:
  Fixture() : context(device) {
    checked(mcCtxGetCurrent(&owner));
    require(owner, "missing active native context");
    checked(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
    context.stream = stream;
    try {
      checked(mcMalloc(reinterpret_cast<void **>(&a), sizeof(Matrix)));
      checked(mcMalloc(reinterpret_cast<void **>(&b), sizeof(Matrix)));
      checked(mcMalloc(reinterpret_cast<void **>(&y), sizeof(Matrix)));
      checked(mcMemcpy(a, left.data(), sizeof(Matrix), mcMemcpyHostToDevice));
      checked(mcMemcpy(b, right.data(), sizeof(Matrix), mcMemcpyHostToDevice));
      reset();
    } catch (...) {
      release();
      throw;
    }
  }
  Fixture(const Fixture &) = delete;
  Fixture &operator=(const Fixture &) = delete;
  ~Fixture() { release(); }

  void reset() {
    checked(mcMemcpy(y, sentinel.data(), sizeof(Matrix), mcMemcpyHostToDevice));
  }

  Matrix result() const {
    checked(mcStreamSynchronize(stream));
    Matrix values{};
    checked(mcMemcpy(values.data(), y, sizeof(Matrix), mcMemcpyDeviceToHost));
    return values;
  }

  Contract::Args args() const {
    return {tensor(a), tensor(b), tensor(y)};
  }

  void verify_blas() {
    mcblasHandle_t handle{};
    checked(mcblasCreate(&handle));
    try {
      checked(mcblasSetStream(handle, stream));
      const float alpha = 1.f, beta = 0.f;
      // Column-major mcBLAS computes the transpose of the row-major product.
      checked(mcblasSgemm(handle, MCBLAS_OP_N, MCBLAS_OP_N, 2, 2, 2,
                          &alpha, b, 2, a, 2, &beta, y, 2));
      require(result() == expected, "native mcBLAS reference differs");
      reset();
    } catch (...) {
      mcblasDestroy(handle);
      throw;
    }
    checked(mcblasDestroy(handle));
  }

  Context context;
  mcCtx_t owner{};
  mcStream_t stream{};

private:
  static Tensor tensor(float *data) {
    return Tensor(data, {2, 2}, DataType::kFloat32, device);
  }

  void release() noexcept {
    if (a)
      mcFree(a);
    if (b)
      mcFree(b);
    if (y)
      mcFree(y);
    mcStreamDestroy(stream);
  }

  float *a{}, *b{}, *y{};
};

struct AlternateContext {
  explicit AlternateContext(mcCtx_t primary) : primary(primary) {
    checked(mcCtxCreate(&value, 0, device.index()));
  }
  ~AlternateContext() {
    mcCtxDestroy(value);
    mcCtxSetCurrent(primary);
  }
  mcCtx_t primary{}, value{};
};

const auto &registry = sdk::global_registry();
const Policy native{std::string("pilot.metax.gemm.0:") + Contract::hash};

bool run_and_record(sdk::Plan<Contract> &plan, const Fixture &fixture,
                    const char *label) {
  try {
    plan.run(fixture.context, fixture.args());
    const bool correct = fixture.result() == expected;
    std::cout << label << " ran correct=" << correct << std::endl;
    return correct;
  } catch (const std::exception &error) {
    std::cout << label << " threw: " << error.what() << std::endl;
    return false;
  }
}

int probe() {
  checked(mcSetDevice(device.index()));
  char bus[32]{};
  checked(mcDeviceGetPCIBusId(bus, sizeof(bus), device.index()));
  require(std::string(bus) == "0000:3c:00.0", "unexpected C500 ordinal");
  Fixture primary;
  primary.verify_blas();
  std::optional<sdk::Plan<Contract>> plan(
      registry.prepare<Contract>(primary.context, primary.args(), {}, native));
  require(run_and_record(*plan, primary, "primary_plan"), "primary plan failed");
  primary.reset();
  Context default_stream(device);
  const auto args = primary.args();
  functional::gemm(default_stream, args.a, args.b, args.y, {}, native);
  checked(mcStreamSynchronize(nullptr));
  require(primary.result() == expected, "primary default stream produced wrong output");
  std::cout << "primary_default_stream_correct=1" << std::endl;
  primary.reset();

  AlternateContext alternate(primary.owner);
  Fixture second;
  require(second.owner == alternate.value && second.owner != primary.owner,
          "expected two distinct native contexts");
  second.verify_blas();
  int current = -1;
  checked(mcGetDevice(&current));
  require(current == device.index(), "alternate context changed ordinal");
  std::cout << "native_blas_both_contexts=1 same_ordinal=" << current << std::endl;

  auto foreign = second.context;
  foreign.stream = primary.stream;
  const bool accepts_foreign_stream = bool(
      registry.can_prepare<Contract>(foreign, second.args(), {}, native));
  std::cout << "accepts_foreign_stream=" << accepts_foreign_stream << std::endl;
  if (!accepts_foreign_stream) {
    try {
      registry.prepare<Contract>(foreign, second.args(), {}, native);
      throw std::logic_error("foreign stream prepare succeeded");
    } catch (const std::invalid_argument &) {
      std::cout << "foreign_stream_prepare_rejected=1" << std::endl;
    }
    try {
      plan->run(foreign, second.args());
      throw std::logic_error("foreign stream run succeeded");
    } catch (const std::invalid_argument &) {
      std::cout << "foreign_stream_run_rejected=1" << std::endl;
    }
    require(second.result() == sentinel, "foreign stream rejection wrote output");
  }

  const auto local_support =
      registry.can_prepare<Contract>(second.context, second.args(), {}, native);
  if (local_support) {
    auto local = registry.prepare<Contract>(second.context, second.args(), {}, native);
    run_and_record(local, second, "independent_alternate_plan");
  } else {
    std::cout << "independent_alternate_plan unsupported: " << local_support.reason
              << std::endl;
  }
  second.reset();
  bool rejected = false;
  try {
    plan->run(second.context, second.args());
    std::cout << "primary_plan_from_alternate accepted correct="
              << (second.result() == expected) << std::endl;
  } catch (const std::invalid_argument &error) {
    rejected = true;
    std::cout << "primary_plan_from_alternate rejected: " << error.what()
              << " output_preserved=" << (second.result() == sentinel)
              << std::endl;
  }
  const bool qualified = !accepts_foreign_stream && rejected &&
                         second.result() == sentinel && !local_support;
  plan.reset();
  mcCtx_t after_release{};
  checked(mcCtxGetCurrent(&after_release));
  require(after_release == second.owner, "plan release changed the caller context");
  std::cout << "owner_release_restored_caller=1" << std::endl;
  return qualified ? 0 : 2;
}
} // namespace

int main() {
  try {
    return probe();
  } catch (const std::exception &error) {
    std::cerr << "probe failed: " << error.what() << '\n';
    return 1;
  }
}
