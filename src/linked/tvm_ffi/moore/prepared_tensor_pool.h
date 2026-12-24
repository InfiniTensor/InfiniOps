#pragma once
#include <dlpack/dlpack.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace infini::ops::linked::tvm_ffi::moore::detail {

// Each recorded attention instance owns its scratch for the graph lifetime.
// The same allocation sequence is prepared outside capture and then reused.
class PreparedTensorPool {
 public:
  struct Request {
    DLDevice device;
    DLDataType dtype;
    int ndim;
    std::unique_ptr<int64_t[]> shape;
    std::unique_ptr<Request> next;
  };
  using Layout = std::unique_ptr<Request>;

  // Allocate independent storage before capture. A plan contains no pointers
  // to eager outputs or to the allocator's short-lived DLTensor prototypes.
  bool Prepare(const Layout& layout, DLPackManagedTensorAllocator allocate) {
    if (!allocate) return false;
    for (auto* item = layout.get(); item; item = item->next.get()) {
      DLTensor desc{};
      desc.device = item->device;
      desc.dtype = item->dtype;
      desc.ndim = item->ndim;
      desc.shape = item->shape.get();
      DLManagedTensorVersioned* tensor = nullptr;
      if (allocate(
              &desc, &tensor, nullptr,
              [](void*, const char* kind, const char* msg) {
                std::fprintf(
                    stderr,
                    "[InfiniOps] MATE scratch allocation failed (%s): %s\n",
                    kind ? kind : "unknown", msg ? msg : "no details");
              }) ||
          !tensor)
        return false;
      slots_.emplace_back(tensor, [](DLManagedTensorVersioned* p) {
        if (p->deleter) p->deleter(p);
      });
    }
    return true;
  }

  class Scope {
   public:
    Scope(PreparedTensorPool& pool, DLPackManagedTensorAllocator upstream,
          Layout* record)
        : previous_(current_) {
      if (!upstream || previous_ == &pool) return;
      pool.record_ = record;
      pool.upstream_ = upstream;
      pool.cursor_ = 0;
      current_ = &pool;
      active_ = true;
    }
    bool active() const { return active_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { current_ = previous_; }

   private:
    PreparedTensorPool* previous_;
    bool active_ = false;
  };

  static int Allocate(DLTensor* prototype, DLManagedTensorVersioned** out,
                      void* error_ctx,
                      void (*SetError)(void*, const char*,
                                       const char*)) noexcept {
    const auto fail = [&](const char* message) {
      if (SetError) SetError(error_ctx, "RuntimeError", message);
      return -1;
    };
    if (!current_ || !current_->upstream_)
      return fail("MATE scratch allocator has no active prepared instance");
    if (!out || !prototype || prototype->ndim < 0 ||
        (prototype->ndim && !prototype->shape))
      return fail("MATE scratch descriptor is invalid");
    auto& pool = *current_;
    if (pool.record_) {
      auto item = std::unique_ptr<Request>(new (std::nothrow) Request{
          prototype->device, prototype->dtype, prototype->ndim, {}, {}});
      if (!item) return fail("MATE scratch descriptor allocation failed");
      if (item->ndim) {
        item->shape.reset(new (std::nothrow) int64_t[item->ndim]);
        if (!item->shape) return fail("MATE scratch shape allocation failed");
        std::copy_n(prototype->shape, item->ndim, item->shape.get());
      }
      const int result = pool.upstream_(prototype, out, error_ctx, SetError);
      if (result) return result;
      *pool.record_ = std::move(item);
      pool.record_ = &(*pool.record_)->next;
      return 0;
    }
    const auto index = pool.cursor_++;
    if (index >= pool.slots_.size())
      return fail("MATE scratch allocation sequence is invalid");
    const auto& retained = pool.slots_[index];
    const auto& saved = retained->dl_tensor;
    if (saved.device.device_type != prototype->device.device_type ||
        saved.device.device_id != prototype->device.device_id ||
        saved.ndim != prototype->ndim ||
        saved.dtype.code != prototype->dtype.code ||
        saved.dtype.bits != prototype->dtype.bits ||
        saved.dtype.lanes != prototype->dtype.lanes)
      return fail("MATE scratch signature changed after preparation");
    for (int i = 0; i < saved.ndim; ++i)
      if (saved.shape[i] != prototype->shape[i])
        return fail("MATE scratch shape changed after preparation");
    struct View {
      DLManagedTensorVersioned tensor;
      std::shared_ptr<DLManagedTensorVersioned> owner;
    };
    auto* view = new (std::nothrow) View{*retained, retained};
    if (!view) return fail("MATE scratch view allocation failed");
    view->tensor.manager_ctx = view;
    view->tensor.deleter = [](DLManagedTensorVersioned* p) {
      delete static_cast<View*>(p->manager_ctx);
    };
    *out = &view->tensor;
    return 0;
  }

 private:
  DLPackManagedTensorAllocator upstream_ = nullptr;
  Layout* record_ = nullptr;
  size_t cursor_ = 0;
  std::vector<std::shared_ptr<DLManagedTensorVersioned>> slots_;
  inline static thread_local PreparedTensorPool* current_ = nullptr;
};
}  // namespace infini::ops::linked::tvm_ffi::moore::detail
