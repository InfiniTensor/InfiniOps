#pragma once

#include "../common/runtime.h"
#include <infini/ops/contracts/conv2d.h>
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
class NoQualifiedForwardGraph : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

class ForwardGraph {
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
  ForwardGraph(const Context &context, cudnnHandle_t handle, const Tensor &x,
                const Tensor &y, const Tensor &w,
                const contracts::Conv2d::Attrs &attrs, std::size_t limit)
      : context_(current_context(context)),
        alignment_{4,4,4} {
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
    auto &op = descriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
    set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, conv.value);
    set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_TYPE_BACKEND_DESCRIPTOR, tx.value);
    set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_TYPE_BACKEND_DESCRIPTOR, ty.value);
    set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, CUDNN_TYPE_BACKEND_DESCRIPTOR, tw.value);
    set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_TYPE_FLOAT, 1.f);
    set(op, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, CUDNN_TYPE_FLOAT, 0.f);
    finalize(op);
    auto &graph = descriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    set(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, handle);
    set(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, op.value);
    const auto graph_status = cudnnBackendFinalize(graph.value);
    if (graph_status == CUDNN_STATUS_NOT_SUPPORTED)
      throw NoQualifiedForwardGraph("convolution forward operation graph is unsupported");
    check(graph_status, "finalize strict convolution forward operation graph");
    auto &heuristic = descriptor(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
    set(heuristic, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, graph.value);
    set(heuristic, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, CUDNN_HEUR_MODE_INSTANT);
    const auto heuristic_status = cudnnBackendFinalize(heuristic.value);
    if (heuristic_status == CUDNN_STATUS_NOT_SUPPORTED)
      throw NoQualifiedForwardGraph("strict convolution forward heuristic is unsupported");
    check(heuristic_status, "finalize strict convolution forward heuristic");
    std::int64_t count = 0;
    check(cudnnBackendGetAttribute(heuristic.value, CUDNN_ATTR_ENGINEHEUR_RESULTS,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr), "query convolution engine count");
    if (count <= 0) throw NoQualifiedForwardGraph("no convolution backend engine configurations");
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
                  note == CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC;
      if (reject) continue;
      auto &plan = descriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
      set(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, handle);
      set(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, configurations[i]);
      const auto finalized = cudnnBackendFinalize(plan.value);
      if (finalized == CUDNN_STATUS_NOT_SUPPORTED) continue;
      check(finalized, "finalize strict convolution forward execution plan");
      std::int64_t bytes = 0;
      check(cudnnBackendGetAttribute(plan.value, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
          CUDNN_TYPE_INT64, 1, nullptr, &bytes), "query convolution backend workspace");
      if (bytes < 0 || static_cast<std::uint64_t>(bytes) > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("convolution backend workspace exceeds addressable size");
      if (static_cast<std::uint64_t>(bytes) > limit) continue;
      workspace_ = static_cast<std::size_t>(bytes);
      plan_ = plan.value;
      break;
    }
    if (!plan_) throw NoQualifiedForwardGraph("no convolution backend engine honors the numeric policy");
    } catch (...) {
      release();
      throw;
    }
  }

  ~ForwardGraph() noexcept { release(); }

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
    check(cudnnBackendExecute(handle, plan_, pack.value), "submit convolution backend forward");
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

} // namespace infini::ops::nvidia::cudnn
