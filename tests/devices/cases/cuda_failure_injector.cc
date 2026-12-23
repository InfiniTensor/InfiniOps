// Test-only interposition for isolated CUDA failure/recovery workers.
#include <atomic>
#include <cstddef>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <unistd.h>

namespace {
constexpr int kAllocation = 1;
constexpr int kGemm = 2;
std::atomic<int> pending{0};
std::atomic<int> fired{0};

template <std::size_t Size>
bool inject(int fault, const char (&message)[Size]) {
    if (!pending.compare_exchange_strong(fault, 0)) {
        return false;
    }
    fired.store(fault);
    [[maybe_unused]] const auto written = write(STDERR_FILENO, message, Size - 1);
    return true;
}

void* resolve(const char* soname, const char* name) {
    if (void* symbol = dlsym(RTLD_NEXT, name)) {
        return symbol;
    }
    // The Python extension may have loaded its dependencies in a local scope.
    void* library = dlopen(soname, RTLD_LAZY | RTLD_NOLOAD);
    if (!library) {
        return nullptr;
    }
    void* symbol = dlsym(library, name);
    dlclose(library);
    return symbol;
}
} // namespace

extern "C" int infiniops_test_arm_fault(int fault) {
    if ((fault != kAllocation && fault != kGemm) || fired.load() != 0) {
        return 0;
    }
    int unarmed = 0;
    return pending.compare_exchange_strong(unarmed, fault);
}

extern "C" int infiniops_test_fault_fired() {
    return fired.load();
}

extern "C" cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
    if (inject(kAllocation, "INFINIOPS_FAULT:cudaMalloc\n")) {
        *pointer = nullptr;
        return cudaErrorMemoryAllocation;
    }
    static auto original = reinterpret_cast<decltype(&cudaMalloc)>(resolve("libcudart.so.12", "cudaMalloc"));
    return original ? original(pointer, bytes) : cudaErrorUnknown;
}

extern "C" cudaError_t cudaMallocAsync(void** pointer, std::size_t bytes, cudaStream_t stream) {
    if (inject(kAllocation, "INFINIOPS_FAULT:cudaMallocAsync\n")) {
        *pointer = nullptr;
        return cudaErrorMemoryAllocation;
    }
    static auto original = reinterpret_cast<decltype(&cudaMallocAsync)>(resolve("libcudart.so.12", "cudaMallocAsync"));
    return original ? original(pointer, bytes, stream) : cudaErrorUnknown;
}

extern "C" cublasStatus_t cublasGemmEx(
    cublasHandle_t handle, cublasOperation_t trans_a, cublasOperation_t trans_b,
    int m, int n, int k, const void* alpha, const void* a, cudaDataType_t a_type,
    int lda, const void* b, cudaDataType_t b_type, int ldb, const void* beta,
    void* c, cudaDataType_t c_type, int ldc, cublasComputeType_t compute_type,
    cublasGemmAlgo_t algorithm) {
    if (inject(kGemm, "INFINIOPS_FAULT:cublasGemmEx\n")) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    using Gemm = cublasStatus_t (*)(
        cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*,
        const void*, cudaDataType_t, int, const void*, cudaDataType_t, int, const void*,
        void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
    static auto original = reinterpret_cast<Gemm>(resolve("libcublas.so.12", "cublasGemmEx"));
    return original ? original(handle, trans_a, trans_b, m, n, k, alpha, a, a_type,
                               lda, b, b_type, ldb, beta, c, c_type, ldc, compute_type,
                               algorithm)
                    : CUBLAS_STATUS_INTERNAL_ERROR;
}
