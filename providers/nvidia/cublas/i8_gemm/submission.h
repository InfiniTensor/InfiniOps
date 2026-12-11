#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include "../../../common/cuda_style/view_storage.h"
#include "../common/handle_owner.h"

#include <climits>
#include <cstdint>
#include <limits>
#include <optional>

namespace infini::ops::nvidia_i8_gemm_detail {

struct Layout {
  std::size_t m, n;
  std::int64_t cr, cc, ar, br, sar, sbr, biasr, biasc;
};

void Epilogue(void *, const std::int32_t *, const float *, const float *,
              const void *, DataType, Layout, cudaStream_t);

class Submission {
public:
  static bool supports(const Tensor &c, const Tensor &a, const Tensor &as,
                       const Tensor &b, const Tensor &bs, const std::optional<Tensor> &bias) {
    using cuda_style::nonoverlapping_output;
    using cuda_style::overlaps;
    using cuda_style::span_bytes;
    if (c.device().type() != Device::Type::kNvidia || c.ndim() != 2 ||
        a.ndim() != 2 || b.ndim() != 2 || a.dtype() != DataType::kInt8 ||
        b.dtype() != DataType::kInt8 ||
        (c.dtype() != DataType::kFloat16 && c.dtype() != DataType::kBFloat16 &&
         c.dtype() != DataType::kFloat32) ||
        as.dtype() != DataType::kFloat32 || bs.dtype() != DataType::kFloat32 ||
        c.device() != a.device() || c.device() != b.device() ||
        c.device() != as.device() || c.device() != bs.device())
      return false;
    const auto m = c.size(0), n = c.size(1), k = a.size(1);
    if (!m || !n || !k || m > INT_MAX || n > INT_MAX || k > INT_MAX || n % 4 ||
        k % 4 || a.size(0) != m || b.shape() != Tensor::Shape{k, n} ||
        as.shape() != Tensor::Shape{m, 1} || bs.shape() != Tensor::Shape{n, 1} ||
        a.strides().size() != 2 || b.strides().size() != 2 || as.strides().size() != 2 ||
        bs.strides().size() != 2 || a.stride(1) != 1 || b.stride(0) != 1 ||
        a.stride(0) < std::int64_t(k) || b.stride(1) < std::int64_t(k) ||
        a.stride(0) > INT_MAX || b.stride(1) > INT_MAX || a.stride(0) % 4 ||
        b.stride(1) % 4 || !nonoverlapping_output(c) || as.stride(0) < 1 ||
        bs.stride(0) < 1)
      return false;
    // Bound the worst-case INT8 dot product and temporary allocation.
    if (k > std::size_t(INT_MAX) / 16384 ||
        m > std::numeric_limits<std::size_t>::max() / n / sizeof(std::int32_t))
      return false;
    int device = -1, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device != c.device().index() ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major * 10 + minor < 75 || (c.dtype() == DataType::kBFloat16 && major < 8))
      return false;
    if (bias && (bias->device() != c.device() || bias->dtype() != c.dtype() || bias->shape() != c.shape()))
      return false;
    std::size_t cb = 0;
    if (!span_bytes(c, cb))
      return false;
    const auto clear = [&](const Tensor &input) {
      std::size_t bytes = 0;
      return span_bytes(input, bytes) && !overlaps(c, cb, input, bytes) &&
             (!bytes || reinterpret_cast<std::uintptr_t>(input.data()) % input.element_size() == 0);
    };
    if (!clear(a) || !clear(b) || !clear(as) || !clear(bs) || (bias && !clear(*bias)))
      return false;
    return reinterpret_cast<std::uintptr_t>(a.data()) % 4 == 0 &&
           reinterpret_cast<std::uintptr_t>(b.data()) % 4 == 0 &&
           reinterpret_cast<std::uintptr_t>(c.data()) % c.element_size() == 0;
  }

  Submission(const Tensor &c, const Tensor &a, const Tensor &as, const Tensor &b,
             const Tensor &bs, const std::optional<Tensor> &bias)
      : dtype_(c.dtype()), scratch_offset_(scratch_offset(c)),
        layout_{c.size(0), c.size(1), c.stride(0), c.stride(1), a.stride(0), b.stride(1),
                as.stride(0), bs.stride(0), bias ? bias->stride(0) : 0, bias ? bias->stride(1) : 0},
        owner_(NvidiaGemmHandle::Acquire(c.device().index())) {}

  std::size_t workspace_size() const { return scratch_offset_ + kBlasWorkspace; }

  void run(cudaStream_t stream, void *workspace, std::size_t capacity, const Tensor &c,
           const Tensor &a, const Tensor &as, const Tensor &b, const Tensor &bs,
           const std::optional<Tensor> &bias) const {
    if (!supports(c, a, as, b, bs, bias))
      throw std::invalid_argument("unsupported I8Gemm operands");
    if (!workspace || capacity < workspace_size() || reinterpret_cast<std::uintptr_t>(workspace) % 256)
      throw std::invalid_argument("I8Gemm requires aligned caller workspace");
    for (const auto *tensor : {&c, &a, &as, &b, &bs})
      if (workspace_overlaps(workspace, *tensor))
        throw std::invalid_argument("I8Gemm workspace aliases tensor");
    if (bias && workspace_overlaps(workspace, *bias))
      throw std::invalid_argument("I8Gemm workspace aliases bias");

    const auto handle = owner_->get();
    check(cublasSetStream(handle, stream));
    check(cublasSetWorkspace(handle, static_cast<char *>(workspace) + scratch_offset_, kBlasWorkspace));
    check(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    check(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    const std::int32_t alpha = 1, beta = 0;
    // Compute C^T = B^T * A^T for the fixed row-major/column-major inputs.
    check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, int(layout_.n), int(layout_.m),
        int(a.size(1)), &alpha, b.data(), CUDA_R_8I, int(layout_.br), a.data(), CUDA_R_8I,
        int(layout_.ar), &beta, workspace, CUDA_R_32I, int(layout_.n), CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT));
    Epilogue(const_cast<void *>(c.data()), static_cast<const std::int32_t *>(workspace),
        static_cast<const float *>(as.data()), static_cast<const float *>(bs.data()),
        bias ? bias->data() : nullptr, dtype_, layout_, stream);
  }

private:
  static constexpr std::size_t kBlasWorkspace = 4 * 1024 * 1024;

  static std::size_t scratch_offset(const Tensor &c) {
    const auto bytes = c.size(0) * c.size(1) * sizeof(std::int32_t);
    if (bytes > std::numeric_limits<std::size_t>::max() - 255 - kBlasWorkspace)
      throw std::invalid_argument("I8Gemm workspace size overflow");
    return (bytes + 255) & ~std::size_t(255);
  }

  bool workspace_overlaps(const void *workspace, const Tensor &tensor) const {
    std::size_t bytes = 0;
    if (!cuda_style::span_bytes(tensor, bytes))
      return true;
    const auto lhs = reinterpret_cast<std::uintptr_t>(workspace);
    const auto rhs = reinterpret_cast<std::uintptr_t>(tensor.data());
    return bytes && (lhs <= rhs ? rhs - lhs < workspace_size() : lhs - rhs < bytes);
  }

  static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("I8Gemm cublas error " + std::to_string(int(status)));
  }

  DataType dtype_;
  std::size_t scratch_offset_;
  Layout layout_;
  std::shared_ptr<NvidiaGemmHandle> owner_;
};

} // namespace infini::ops::nvidia_i8_gemm_detail
