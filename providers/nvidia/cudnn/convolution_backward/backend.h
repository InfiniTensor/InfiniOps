#pragma once

#include "../common/runtime.h"
#include <infini/ops/contracts/convolution_backward.h>
#include <cudnn_graph.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infini::ops::nvidia::cudnn {

// Owned by a typed Plan, never a process-global execution-plan cache. The
// caller retains the existing Handle owner and workspace until completion.
class BackwardGraph {
  struct Descriptor {
    explicit Descriptor(cudnnBackendDescriptorType_t type) {
      provider_detail::checked_create(value, [type](auto *out) {
        return cudnnBackendCreateDescriptor(type, out);
      }, check, "create convolution backend descriptor");
    }
    ~Descriptor() noexcept {
      if (value) cleanup_status("destroying convolution backend descriptor",
                                 cudnnBackendDestroyDescriptor(value));
    }
    cudnnBackendDescriptor_t value{};
  };

 public:
  BackwardGraph(const Context &context, cudnnHandle_t handle, const Tensor &x,
                const Tensor &y, const Tensor &w,
                const contracts::ConvolutionBackward::Attrs &attrs, bool data)
      : context_(current_context(context)),
        alignment_{32,32,32} {
    // The parent provides aligned workspace views for offset bindings. Keeping
    // descriptor alignment fixed also keeps the numeric engine choice stable.
    try {
    auto &tx = tensor(x, 'x', alignment_[0]);
    auto &ty = tensor(y, 'y', alignment_[1]);
    auto &tw = tensor(w, 'w', alignment_[2]);
    auto &conv = descriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
    set(conv, CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_FLOAT);
    set(conv, CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, CUDNN_CROSS_CORRELATION);
    set(conv, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, std::int64_t{2});
    array(conv, CUDNN_ATTR_CONVOLUTION_DILATIONS, attrs.dilation);
    array(conv, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, attrs.stride);
    array(conv, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, attrs.padding);
    array(conv, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, attrs.padding);
    finalize(conv);
    auto &op = descriptor(data ? CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR
                               : CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR);
    set(op, data ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC
                 : CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, conv.value);
    set(op, data ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX
                 : CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, tx.value);
    set(op, data ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY
                 : CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, ty.value);
    set(op, data ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W
                 : CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, tw.value);
    set(op, data ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA
                 : CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA, CUDNN_TYPE_FLOAT, 1.f);
    set(op, data ? CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA
                 : CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA, CUDNN_TYPE_FLOAT, 0.f);
    finalize(op);
    auto &graph = descriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    set(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, handle);
    set(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, op.value);
    finalize(graph);
    auto &heuristic = descriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
    set(heuristic, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, graph.value);
    set(heuristic, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, CUDNN_HEUR_MODE_INSTANT);
    finalize(heuristic);
    std::int64_t count = 0;
    check(cudnnBackendGetAttribute(heuristic.value, CUDNN_ATTR_ENGINEHEUR_RESULTS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr), "query convolution engine count");
    if (count <= 0) throw std::invalid_argument("no convolution backend engine configurations");
    std::vector<cudnnBackendDescriptor_t> configurations;
    for (std::int64_t i = 0; i < count; ++i)
      configurations.push_back(descriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR).value);
    check(cudnnBackendGetAttribute(heuristic.value, CUDNN_ATTR_ENGINEHEUR_RESULTS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count, configurations.data()), "get convolution engines");
    // Selection is descriptor-only, before any user computation is submitted.
    for (std::int64_t i = 0; i < count; ++i) {
      auto &engine = descriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
      check(cudnnBackendGetAttribute(configurations[i], CUDNN_ATTR_ENGINECFG_ENGINE,
          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, nullptr, &engine.value), "get convolution engine");
      std::int64_t notes_count = 0;
      check(cudnnBackendGetAttribute(engine.value, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
          CUDNN_TYPE_NUMERICAL_NOTE, 0, &notes_count, nullptr), "query convolution numerical notes");
      std::vector<cudnnBackendNumericalNote_t> notes(notes_count);
      if (notes_count)
        check(cudnnBackendGetAttribute(engine.value, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE,
            CUDNN_TYPE_NUMERICAL_NOTE, notes_count, &notes_count, notes.data()), "get convolution notes");
      bool reject = false;
      for (auto note : notes)
        reject |= note == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS ||
                  note == CUDNN_NUMERICAL_NOTE_TENSOR_CORE ||
                  note == CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION ||
                  (attrs.deterministic && note == CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC);
      if (reject) continue;
      auto &plan = descriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
      set(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, handle);
      set(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, configurations[i]);
      if (cudnnBackendFinalize(plan.value) != CUDNN_STATUS_SUCCESS) continue;
      std::int64_t bytes = 0;
      check(cudnnBackendGetAttribute(plan.value, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
          CUDNN_TYPE_INT64, 1, nullptr, &bytes), "query convolution backend workspace");
      if (bytes < 0 || static_cast<std::uint64_t>(bytes) > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("convolution backend workspace exceeds addressable size");
      workspace_ = static_cast<std::size_t>(bytes);
      plan_ = plan.value;
      break;
    }
    if (!plan_) throw std::invalid_argument("no convolution backend engine honors the numeric policy");
    } catch (...) {
      release();
      throw;
    }
  }

  ~BackwardGraph() noexcept { release(); }

  std::size_t workspace_size() const { return workspace_; }
  void validate(const Context &context, const Tensor &x, const Tensor &y, const Tensor &w) const {
    if (current_context(context) != context_ || alignment(x) < alignment_[0] ||
        alignment(y) < alignment_[1] || alignment(w) < alignment_[2])
      throw std::invalid_argument("convolution backend rebind changed context or required alignment");
  }
  std::unique_ptr<Descriptor> bind(const Context &context,
                                  const Tensor &x, const Tensor &y, const Tensor &w) const {
    auto pack = std::make_unique<Descriptor>(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    const std::array<std::int64_t,3> ids{'x','y','w'};
    const std::array<void *,3> pointers{const_cast<void *>(x.data()),const_cast<void *>(y.data()),
                                       const_cast<void *>(w.data())};
    set(*pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, context.workspace);
    check(cudnnBackendSetAttribute(pack->value, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
        CUDNN_TYPE_INT64, ids.size(), ids.data()), "set convolution binding IDs");
    check(cudnnBackendSetAttribute(pack->value, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
        CUDNN_TYPE_VOID_PTR, pointers.size(), pointers.data()), "set convolution bindings");
    finalize(*pack);
    return pack;
  }
  void submit(cudnnHandle_t handle, const Descriptor &pack) const {
    // An execution error may follow partial submission. Never select/retry here.
    check(cudnnBackendExecute(handle, plan_, pack.value), "submit convolution backend gradient");
  }

 private:
  void release() noexcept {
    if (resources_.empty()) return;
    const auto pushed = cuCtxPushCurrent(context_);
    cleanup_status("selecting convolution backend context", pushed);
    if (pushed != CUDA_SUCCESS) {
      // A failed context selection is a device/teardown failure; do not destroy
      // GPU execution resources in an unrelated context.
      for (auto &resource : resources_) (void)resource.release();
      resources_.clear();
      return;
    }
    while (!resources_.empty()) resources_.pop_back();
    CUcontext previous{};
    cleanup_status("restoring convolution backend context", cuCtxPopCurrent(&previous));
  }
  static std::int64_t alignment(const Tensor &tensor) {
    if (!tensor.data()) return alignof(float);
    const auto address = reinterpret_cast<std::uintptr_t>(tensor.data());
    std::int64_t result = 1;
    while (result < 32 && address % (2*result) == 0) result *= 2;
    return result;
  }
  template<class T> static void set(const Descriptor &d, cudnnBackendAttributeName_t name,
                                    cudnnBackendAttributeType_t type, const T &value) {
    check(cudnnBackendSetAttribute(d.value,name,type,1,&value), "set convolution backend attribute");
  }
  template<class V> static void array(const Descriptor &d, cudnnBackendAttributeName_t name, const V &v) {
    check(cudnnBackendSetAttribute(d.value,name,CUDNN_TYPE_INT64,v.size(),v.data()),
          "set convolution backend spatial attribute");
  }
  static void finalize(const Descriptor &d) { check(cudnnBackendFinalize(d.value), "finalize convolution descriptor"); }
  Descriptor &descriptor(cudnnBackendDescriptorType_t type) {
    resources_.push_back(std::make_unique<Descriptor>(type));
    return *resources_.back();
  }
  Descriptor &tensor(const Tensor &t, std::int64_t id, std::int64_t align) {
    auto &d = descriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    std::vector<std::int64_t> dimensions(t.shape().begin(),t.shape().end());
    std::vector<std::int64_t> strides(t.strides().begin(),t.strides().end());
    set(d,CUDNN_ATTR_TENSOR_UNIQUE_ID,CUDNN_TYPE_INT64,id);
    set(d,CUDNN_ATTR_TENSOR_DATA_TYPE,CUDNN_TYPE_DATA_TYPE,CUDNN_DATA_FLOAT);
    set(d,CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,CUDNN_TYPE_INT64,align);
    array(d,CUDNN_ATTR_TENSOR_DIMENSIONS,dimensions);
    array(d,CUDNN_ATTR_TENSOR_STRIDES,strides);
    finalize(d);
    return d;
  }

  CUcontext context_;
  std::array<std::int64_t,3> alignment_;
  std::vector<std::unique_ptr<Descriptor>> resources_;
  cudnnBackendDescriptor_t plan_{};
  std::size_t workspace_ = 0;
};

// Staging is needed only for offset bindings. Ordinary aligned PyTorch tensors
// take the original addresses and submit no extra copies. Workspace reserves
// the possible views at prepare time so metadata-only Plans can also rebind.
class AlignedBackwardBindings {
 public:
  enum Slot { Input, Weight, GradOut, GradInput, GradWeight, GradBias, Count };
  using Offsets = std::array<std::size_t,Count>;
  static constexpr auto kNoStaging = std::numeric_limits<std::size_t>::max();
  static std::array<const Tensor *,Count> tensors(const contracts::ConvolutionBackward::Args &args) {
    return {&args.input,&args.weight,&args.grad_out,
            args.grad_input ? &*args.grad_input : nullptr,
            args.grad_weight ? &*args.grad_weight : nullptr,
            args.grad_bias ? &*args.grad_bias : nullptr};
  }
  static Offsets reserve(const contracts::ConvolutionBackward::Args &args, std::size_t &bytes) {
    Offsets offsets; offsets.fill(kNoStaging);
    const auto operands = tensors(args);
    const bool any = args.grad_input || args.grad_weight || args.grad_bias;
    const std::array<bool,Count> needed{bool(args.grad_weight),bool(args.grad_input),any,
        bool(args.grad_input),bool(args.grad_weight),bool(args.grad_bias)};
    for (std::size_t i=0;i<Count;++i) if (needed[i]) {
      if (bytes > kNoStaging-31) throw std::invalid_argument("convolution staging offset overflow");
      bytes = (bytes+31)&~std::size_t{31};
      const auto count = operands[i]->numel();
      if (count > (kNoStaging-bytes)/sizeof(float))
        throw std::invalid_argument("convolution staging size overflow");
      offsets[i] = bytes;
      bytes += count*sizeof(float);
    }
    return offsets;
  }
  AlignedBackwardBindings(const Context &context, const contracts::ConvolutionBackward::Args &args,
                          const Offsets &offsets) : original_(tensors(args)), effective_(original_) {
    if (context.workspace && reinterpret_cast<std::uintptr_t>(context.workspace)%32)
      throw std::invalid_argument("convolution workspace requires 32-byte alignment");
    for (std::size_t i=0;i<Count;++i)
      if (offsets[i]!=kNoStaging && reinterpret_cast<std::uintptr_t>(original_[i]->data())%32) {
        auto *pointer = static_cast<std::byte *>(context.workspace)+offsets[i];
        staged_[i].emplace(pointer,original_[i]->shape(),original_[i]->dtype(),
                           original_[i]->device(),original_[i]->strides());
        effective_[i] = &*staged_[i];
      }
  }
  const Tensor &operator[](Slot slot) const { return *effective_[slot]; }
  void copy_inputs(const Context &context) const { copy(context,0,GradInput,false); }
  void copy_outputs(const Context &context) const { copy(context,GradInput,Count,true); }

 private:
  void copy(const Context &context, std::size_t first, std::size_t last, bool output) const {
    for (std::size_t i=first;i<last;++i) if (staged_[i]) {
      const auto *source = output ? effective_[i] : original_[i];
      const auto *destination = output ? original_[i] : effective_[i];
      if (cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(const_cast<void *>(destination->data())),
          reinterpret_cast<CUdeviceptr>(source->data()),source->numel()*sizeof(float),
          static_cast<CUstream>(context.stream)) != CUDA_SUCCESS)
        throw std::runtime_error("submitting convolution alignment copy failed");
    }
  }
  std::array<const Tensor *,Count> original_,effective_;
  std::array<std::optional<Tensor>,Count> staged_;
};
} // namespace infini::ops::nvidia::cudnn
