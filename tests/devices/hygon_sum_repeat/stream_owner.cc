#include <infini/ops/contracts/sum.h>
#include "../cuda_eager_fixture.h"

#include <dlfcn.h>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
enum class Fault { none, wrong_owner, query_error };
Fault fault = Fault::none;
int queries = 0;
} // namespace

// Only interpose in this test executable. Never select or access another GPU.
extern "C" int hipStreamGetDevice(void *stream, int *owner) {
  static auto real = reinterpret_cast<int (*)(void *, int *)>(dlsym(RTLD_NEXT, "hipStreamGetDevice"));
  if (!real) return 1;
  const int rc = real(stream, owner);
  if (rc != 0) return rc;
  ++queries;
  if (fault == Fault::wrong_owner) ++*owner;
  return fault == Fault::query_error ? 1 : 0;
}

namespace {
void check(Device device, DataType dtype) {
  Stream first, second;
  Context original(device), rebound(device);
  original.stream = first.handle;
  rebound.stream = second.handle;
  constexpr std::size_t n = 4 * 316 * 256;
  Buffer a(std::vector<float>(n, 0)), b(std::vector<float>(n / 2, -17));
  const Tensor x(a.data.get(), {1, 4, 2, 316, 256}, dtype, device);
  const Tensor y(b.data.get(), {1, 4, 1, 316, 256}, dtype, device);
  const contracts::Sum::Attrs attrs{std::vector<std::int64_t>{2}, true};
  auto plan = functional::prepare_sum(original, x, y, attrs);
  const auto id = plan.provider_id();
  require(id == (dtype == DataType::kFloat16 ? "hygon_dtk.hygon.reduction.sum.strided"
                                             : std::string("hygon.dtk.sum_axis:") + contracts::Sum::hash),
          "wrong Sum provider");
  plan.validate_execution(rebound, {x, y});
  for (auto scenario : {Fault::wrong_owner, Fault::query_error}) {
    fault = scenario;
    queries = 0;
    bool rejected = false;
    try {
      plan.validate_execution(rebound, {x, y});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected && queries > 0, "bad stream passed plan preflight");
    require(!plan.run_if_supported(rebound, {x, y}, attrs), "bad stream submitted");
    require(!sdk::global_registry().can_prepare<contracts::Sum>(rebound, {x, y}, attrs),
            "bad stream accepted by fallback provider");
    fault = Fault::none;
    require(b.read() == std::vector<float>(n / 2, -17), "bad stream changed output");
    std::cout << "REJECT " << id << " fault=" << static_cast<int>(scenario)
              << " queries=" << queries << std::endl;
  }
  plan.run(rebound, {x, y});
  checked(cudaStreamSynchronize(second.handle));
  require(b.read() == std::vector<float>(n / 2, 0), "valid rebind failed");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_sum_owner ORDINAL");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Device device(Device::Type::kHygon, ordinal);
    check(device, DataType::kBFloat16);
    check(device, DataType::kFloat16);
    std::cout << "HYGON_SUM_OWNER_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
