// Linux shared-SDK test. Count the actual cuBLAS handle calls, including
// releases after the worker body has returned, without a production hook.
#include <infini/ops/contracts/gemm.h>

#include "../cuda_eager_fixture.h"

#include <cublas_v2.h>
#include <dlfcn.h>

#include <atomic>
#include <exception>
#include <iostream>
#include <string_view>
#include <thread>

namespace {
std::atomic<int> created{}, destroyed{};
}

extern "C" cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) {
  static auto create = reinterpret_cast<decltype(&cublasCreate_v2)>(dlsym(RTLD_NEXT, "cublasCreate_v2"));
  if (!create)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  const auto status = create(handle);
  if (status == CUBLAS_STATUS_SUCCESS)
    ++created;
  return status;
}

extern "C" cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
  static auto destroy = reinterpret_cast<decltype(&cublasDestroy_v2)>(dlsym(RTLD_NEXT, "cublasDestroy_v2"));
  if (!destroy)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  const auto status = destroy(handle);
  if (status == CUBLAS_STATUS_SUCCESS)
    ++destroyed;
  return status;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;

void exercise(bool retained) {
  checked(cudaSetDevice(0));
  Stream a, b;
  Context ctx{Device(Device::Type::kNvidia, 0)};
  // Pair two exactly representable BF16 elements in each fixture word.
  Buffer x({1.0f, 1.0f}), y({1.0f, 1.0f}), z({0.0f, 0.0f});
  auto view = [&](const Buffer &buf) {
    return Tensor(buf.data.get(), {2, 2}, DataType::kBFloat16, ctx.device, {2, 1});
  };
  contracts::Gemm::Args args{view(x), view(y), view(z)};
  const Policy policy{"nvidia.cublas.gemm"};
  const int initial = created;
  for (int i = 0; i < 8; ++i) {
    ctx.stream = i % 4 < 2 ? a.handle : b.handle;
    contracts::Gemm::Attrs attrs;
    attrs.allow_reduced_precision_reduction = i % 2;
    auto plan = functional::prepare_gemm_args(ctx, args, attrs, policy);
    require(plan.provider_id() == policy.provider_id && plan.workspace_size_in_bytes() == 0,
            "unexpected GEMM provider or workspace");
    z.reset({0.0f, 0.0f});
    // Buffer uploads use the default stream. Order them before reading
    // or overwriting the same allocations on a nonblocking stream.
    checked(cudaStreamSynchronize(nullptr));
    plan.run(ctx, args);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    require(z.read() == std::vector<float>({1.0f, 1.0f}), "wrong BF16 result");
  }
  require(created == initial + (retained ? 2 : 8), "wrong handle count across precision modes");
  require(destroyed == (retained ? initial : int(created)), "wrong plan release count");
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2 || (std::string_view(argv[1]) != "--retained" && std::string_view(argv[1]) != "--default"))
      throw std::invalid_argument("select --retained or --default for the linked SDK");
    for (int i = 0; i < 2; ++i) {
      std::exception_ptr failure;
      std::thread worker([&] {
        try {
          exercise(std::string_view(argv[1]) == "--retained");
        } catch (...) {
          failure = std::current_exception();
        }
      });
      worker.join();
      if (failure)
        std::rethrow_exception(failure);
      if (created != destroyed)
        throw std::runtime_error("handle survived worker exit");
    }
    std::cout << "created " << created << " destroyed " << destroyed << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
