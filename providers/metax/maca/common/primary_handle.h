#pragma once

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

namespace infini::ops::metax {

struct ContextIdentity {
  mcCtx_t context{};
  unsigned long long id{};

  bool operator==(const ContextIdentity &other) const {
    return context == other.context && id == other.id;
  }
};

inline ContextIdentity current_context() {
  ContextIdentity result;
  if (mcCtxGetCurrent(&result.context) != mcSuccess || !result.context ||
      mcCtxGetId(result.context, &result.id) != mcSuccess)
    return {};
  return result;
}

template <class Library> class PrimaryHandle {
public:
  PrimaryHandle(int ordinal, ContextIdentity owner) : ordinal_(ordinal), owner_(owner) {
    mcCtx_t primary{};
    if (mcDevicePrimaryCtxRetain(&primary, ordinal_) != mcSuccess)
      throw std::runtime_error(message("could not retain its primary context"));
    if (primary != owner_.context || !(current_context() == owner_)) {
      check_cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release unused context");
      throw std::invalid_argument(message("requires the active primary context"));
    }
    const auto status = Library::create(&handle_);
    if (status != Library::success || !handle_) {
      if (handle_)
        check_cleanup(Library::destroy(handle_), "clean up failed creation");
      check_cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release context");
      throw std::runtime_error(message("could not create its handle") + ": " + std::to_string(status));
    }
  }

  PrimaryHandle(const PrimaryHandle &) = delete;
  PrimaryHandle &operator=(const PrimaryHandle &) = delete;

  ~PrimaryHandle() noexcept {
    unsigned long long id = 0;
    if (mcCtxGetId(owner_.context, &id) == mcSuccess && id == owner_.id)
      destroy_handle();
    check_cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release context");
  }

  ContextIdentity owner() const { return owner_; }
  typename Library::Handle get() const { return handle_; }

private:
  static std::string message(const char *what) {
    return std::string("MetaX ") + Library::name + " " + what;
  }

  void destroy_handle() noexcept {
    const bool switch_context = !(current_context() == owner_);
    if (switch_context &&
        !check_cleanup(mcCtxPushCurrent(owner_.context), "enter owning context"))
      return;
    check_cleanup(Library::destroy(handle_), "destroy handle");
    if (switch_context) {
      mcCtx_t removed{};
      check_cleanup(mcCtxPopCurrent(&removed), "restore caller context");
    }
  }

  template <class Status>
  static bool check_cleanup(Status status, const char *operation) noexcept {
    if (status == 0)
      return true;
    std::fprintf(stderr, "InfiniOps MetaX %s: %s failed (%d)\n", Library::name, operation,
                 static_cast<int>(status));
    return false;
  }

  int ordinal_;
  ContextIdentity owner_;
  typename Library::Handle handle_{};
};

template <class Library> auto &worker_handles() {
  // Vendor handle destruction can wait for all queued work. Keep each handle
  // on its owning host thread and retain its runtime primary context.
  static thread_local std::map<int, PrimaryHandle<Library>> handles;
  return handles;
}

template <class Library> bool is_active_primary(int ordinal, ContextIdentity active) {
  const auto &handles = worker_handles<Library>();
  if (const auto found = handles.find(ordinal);
      found != handles.end() && found->second.owner() == active)
    return true;
  unsigned int flags = 0;
  int is_active = 0;
  if (!active.context || mcDevicePrimaryCtxGetState(ordinal, &flags, &is_active) != mcSuccess || !is_active)
    return false;
  mcCtx_t primary{};
  if (mcDevicePrimaryCtxRetain(&primary, ordinal) != mcSuccess)
    return false;
  const auto released = mcDevicePrimaryCtxRelease(ordinal);
  return released == mcSuccess && primary == active.context;
}

template <class Library> auto primary_handle(int ordinal, ContextIdentity owner) {
  auto &handles = worker_handles<Library>();
  if (const auto found = handles.find(ordinal);
      found != handles.end() && !(found->second.owner() == owner))
    handles.erase(found);
  return handles.try_emplace(ordinal, ordinal, owner).first->second.get();
}

} // namespace infini::ops::metax
