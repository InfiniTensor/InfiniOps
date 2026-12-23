#pragma once

#include "../common/runtime.h"

#include <array>
#include <optional>

namespace infini::ops::cambricon {

// Descriptor, heuristic and submission sequence derived from the fixed
// InfiniOps Cambricon GEMM (1ca4777, native/cambricon/ops/gemm/cnblas.h).
template <bool Strict, bool CacheWorkspace = Strict> class GemmSubmission {
  template <class Pointer, auto Destroy> struct Deleter {
    void operator()(Pointer value) const noexcept { (void)Destroy(value); }
  };
  template <class Pointer, auto Destroy>
  using Resource = std::unique_ptr<std::remove_pointer_t<Pointer>, Deleter<Pointer, Destroy>>;
  using MatMul = Resource<cnnlMatMulDescriptor_t, cnnlDestroyMatMulDescriptor>;
  using Algorithm = Resource<cnnlMatMulAlgo_t, cnnlDestroyMatMulAlgo>;
  using Heuristic = Resource<cnnlMatMulHeuristicResult_t, cnnlDestroyMatMulHeuristicResult>;

public:
  GemmSubmission(const Tensor &a, const Tensor &b, const Tensor &out)
      : GemmSubmission(a, b, out, nullptr) {}

  GemmSubmission(const Tensor &a, const Tensor &b, const Tensor &out,
                 void (*configure)(cnnlMatMulDescriptor_t))
      : handle_(create<cnnl::Handle>(cnnlCreate, "cnnlCreate")),
        a_(create<cnnl::Descriptor>(cnnlCreateTensorDescriptor, "cnnlCreateTensorDescriptor A")),
        b_(create<cnnl::Descriptor>(cnnlCreateTensorDescriptor, "cnnlCreateTensorDescriptor B")),
        out_(create<cnnl::Descriptor>(cnnlCreateTensorDescriptor, "cnnlCreateTensorDescriptor output")),
        matmul_(create<MatMul>(cnnlCreateMatMulDescriptor, "cnnlCreateMatMulDescriptor")),
        algorithm_(create<Algorithm>(cnnlCreateMatMulAlgo, "cnnlCreateMatMulAlgo")),
        heuristic_(create<Heuristic>(cnnlCreateMatMulHeuristicResult, "cnnlCreateMatMulHeuristicResult")) {
    // Descriptor policy must be set before selecting the algorithm and workspace.
    if (configure)
      configure(matmul_.get());
    int32_t use_stride = 1;
    check(cnnlSetMatMulDescAttr(matmul_.get(), CNNL_MATMUL_USE_STRIDE,
                              &use_stride, sizeof(use_stride)),
          "cnnlSetMatMulDescAttr");
    const auto batch = out.ndim() > 2 ? out.size(-3) : 1;
    setup(a_.get(), a, batch);
    setup(b_.get(), b, batch);
    setup(out_.get(), out, batch);
    int count = 0;
    auto result = heuristic_.get();
    // The MLU590 runtime can return a usable result with count zero. The
    // following workspace query initializes and validates the selected algorithm.
    const auto status = cnnlGetBatchMatMulExAlgoHeuristic(
        handle_.get(), matmul_.get(), a_.get(), b_.get(), out_.get(), nullptr, 1, &result, &count);
    if constexpr (Strict) {
      // Only the descriptor from Create is owned. The query must fill it in place.
      check(status, "cnnlGetBatchMatMulExAlgoHeuristic");
      cnnl::check<true>(result == heuristic_.get(), "CNNL replaced the GEMM heuristic descriptor");
    } else if (result != heuristic_.get()) {
      heuristic_.reset(result);
    }

    const auto bytes = initialize_workspace_size();
    if constexpr (!Strict) {
      // Keep the legacy allocation convention even when the heuristic reports
      // zero bytes. Modern Plan uses only the caller's workspace.
      void *memory = nullptr;
      (void)cnrtMalloc(&memory, bytes);
      legacy_workspace_.reset(memory);
    }
  }

  ~GemmSubmission() {
    if constexpr (!Strict) {
      (void)cnrtFree(legacy_workspace_.release());
      out_.reset();
      b_.reset();
      a_.reset();
      matmul_.reset();
      algorithm_.reset();
      heuristic_.reset();
    }
  }

  std::size_t workspace_size_in_bytes() const {
    if constexpr (CacheWorkspace)
      if (prepared_workspace_size_)
        return *prepared_workspace_size_;
    std::size_t size = 0;
    check(cnnlGetBatchMatMulExHeuristicResult(heuristic_.get(), algorithm_.get(), &size),
          "cnnlGetBatchMatMulExHeuristicResult");
    return size;
  }

  void execute(void *queue, void *workspace, std::size_t supplied_bytes,
               const Tensor &a, const Tensor &b, const Tensor &out, float alpha, float beta) const {
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(queue)), "cnnlSetQueue");
    if constexpr (!Strict) {
      if (!workspace)
        workspace = legacy_workspace_.get();
      if (!supplied_bytes)
        supplied_bytes = workspace_size_in_bytes();
    }
    check(cnnlBatchMatMulEx(handle_.get(), matmul_.get(), algorithm_.get(), &alpha,
                           a_.get(), a.data(), b_.get(), b.data(), &beta,
                           out_.get(), const_cast<void *>(out.data()), workspace, supplied_bytes),
          "cnnlBatchMatMulEx");
  }

private:
  static void check(cnnlStatus_t status, const char *operation) {
    if constexpr (Strict)
      cnnl::check<true>(status == CNNL_STATUS_SUCCESS, operation);
    // The frozen legacy implementation ignores CNNL return values.
  }

  template <class Owner, class Create>
  static Owner create(Create operation, const char *name) {
    typename Owner::pointer raw = nullptr;
    const auto status = operation(&raw);
    if constexpr (Strict)
      cnnl::check<true>(status == CNNL_STATUS_SUCCESS && raw, name);
    return Owner(raw);
  }

  static void setup(cnnlTensorDescriptor_t descriptor, const Tensor &tensor,
                    std::size_t batch) {
    std::array<int, 3> sizes{static_cast<int>(batch), static_cast<int>(tensor.size(-2)),
                             static_cast<int>(tensor.size(-1))};
    std::array<int, 3> strides{tensor.ndim() > 2 ? static_cast<int>(tensor.stride(-3)) : 0,
                               static_cast<int>(tensor.stride(-2)), static_cast<int>(tensor.stride(-1))};
    const int offset = batch > 1 ? 0 : 1;
    check(cnnlSetTensorDescriptorEx(descriptor, CNNL_LAYOUT_ARRAY, cnnl::data_type(tensor.dtype()),
                                  3 - offset, sizes.data() + offset, strides.data() + offset),
          "cnnlSetTensorDescriptorEx");
  }

  std::size_t initialize_workspace_size() {
    if constexpr (!CacheWorkspace)
      return workspace_size_in_bytes();
    std::size_t size = 0;
    const auto status = cnnlGetBatchMatMulExHeuristicResult(heuristic_.get(), algorithm_.get(), &size);
    if (status == CNNL_STATUS_SUCCESS)
      prepared_workspace_size_ = size;
    else
      check(status, "cnnlGetBatchMatMulExHeuristicResult");
    return size;
  }

  cnnl::Handle handle_;
  cnnl::Descriptor a_, b_, out_;
  MatMul matmul_;
  Algorithm algorithm_;
  Heuristic heuristic_;
  std::optional<std::size_t> prepared_workspace_size_;
  cnnl::DeviceBuffer legacy_workspace_;
};

} // namespace infini::ops::cambricon
