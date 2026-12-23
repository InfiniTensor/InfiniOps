#include "../../../providers/ascend/aclnn/common/f43/workspace_pool_.h"
#include "native/ascend/workspace_pool_.h"

#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
int owner;
int alternate_owner;
int stream;
int graph;
void *current_context = &owner;
bool have_ri = true;
int capture_status;
int capture_error;
int context_error;
int alloc_error;
int sync_error;
int free_failures;
bool null_allocation;
std::map<void *, std::unique_ptr<char[]>> live;
std::string trace;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

aclError capture_info(aclrtStream, int *status, void **model) {
  *status = capture_status;
  *model = capture_status ? &graph : nullptr;
  return capture_error;
}
} // namespace

aclError aclrtGetCurrentContext(aclrtContext *context) {
  *context = current_context;
  return context_error;
}

aclError aclrtMalloc(void **out, std::size_t size, int) {
  trace += 'a';
  if (alloc_error)
    return alloc_error;
  if (null_allocation)
    return ACL_SUCCESS;
  auto allocation = std::make_unique<char[]>(size);
  *out = allocation.get();
  live.emplace(*out, std::move(allocation));
  return ACL_SUCCESS;
}

aclError aclrtSynchronizeStream(aclrtStream s) {
  require(s == &stream, "synchronized the wrong stream");
  trace += 's';
  return sync_error;
}

aclError aclrtSynchronizeDevice() {
  trace += 'd';
  return sync_error;
}

aclError aclrtFree(void *ptr) {
  trace += 'f';
  if (free_failures > 0) {
    --free_failures;
    return 103;
  }
  require(live.erase(ptr) == 1, "freed an invalid workspace pointer");
  return ACL_SUCCESS;
}

void *dlopen(const char *, int) { return &owner; }
void *dlsym(void *, const char *) {
  return have_ri ? reinterpret_cast<void *>(capture_info) : nullptr;
}
int dlclose(void *) { return ACL_SUCCESS; }

template <class Pool, bool KeepGenerations>
void check_pool(std::uint64_t next_capacity) {
  Pool pool;
  auto submit = [&](std::uint64_t bytes, const char *slot = "workspace") {
    const auto &arena = pool.Ensure(&stream, bytes, slot);
    require(bytes == 0 || (arena.capacity >= bytes && live.count(arena.buf)),
            "submitted with invalid workspace");
    trace += 'q';
    return arena.buf;
  };
  auto fail = [&](std::uint64_t size, const char *message, const char *expected_trace,
                  const char *slot = "workspace") {
    trace.clear();
    try {
      submit(size, slot);
    } catch (const std::runtime_error &error) {
      require(std::string(error.what()).find(message) != std::string::npos,
              "unexpected failure");
      require(trace == expected_trace, "failure touched incorrect resources");
      return;
    }
    throw std::runtime_error("allowed submission after an ACL failure");
  };
  auto check_old = [&](void *old) {
    trace.clear();
    require(submit(128) == old && trace == "q" && live.count(old),
            "old allocation changed or the hit performed ACL memory calls");
  };

  alloc_error = 101;
  fail(128, "101", "a");
  alloc_error = 0;
  null_allocation = true;
  fail(128, "returned null", "a");
  null_allocation = false;
  auto *old = submit(128);
  require(live.size() == 1, "first retry did not acquire one live allocation");

  alloc_error = 101;
  fail(256, "101", "a");
  alloc_error = 0;
  check_old(old);

  void *grown;
  if constexpr (KeepGenerations) {
    trace.clear();
    sync_error = 102;
    grown = submit(256);
    sync_error = 0;
    require(grown != old && live.size() == 2 && trace == "aq",
            "pinned growth synchronized or freed a retained generation");
  } else {
    sync_error = 102;
    fail(256, "102", "asf");
    sync_error = 0;
    require(live.size() == 1, "stream sync rollback leaked replacement");
    check_old(old);

    free_failures = 1;
    fail(256, "103", "asff");
    require(live.size() == 1, "retirement rollback leaked replacement");
    check_old(old);

    free_failures = 2;
    fail(256, "103", "asff");
    require(live.size() == 2, "failed rollback did not retain both pointers");
    check_old(old);
    free_failures = 1;
    fail(256, "release unpublished", "f");

    trace.clear();
    grown = submit(256);
    require(grown != old && live.size() == 1 && trace == "fasfq",
            "retry did not release both old generations before submission");
  }

  if (have_ri) {
    capture_status = 1;
    trace.clear();
    require(submit(128) == grown && trace == "q", "capture did not reuse warmed storage");
    fail(128, "must be warmed", "", "cold");
    fail(512, "must be warmed", "");
    require(submit(0) == nullptr && trace == "q", "legal zero-byte capture failed");
    capture_status = 2;
    fail(128, "capture is invalid", "");
    capture_status = 0;
    capture_error = 104;
    fail(128, "104", "");
    capture_error = 0;
  }

  pool.set_capture_mode(true);
  require(submit(256) == grown, "capture flag changed warmed storage");
  fail(512, "must be warmed", "");
  require(submit(0) == nullptr && trace == "q", "capture flag blocked empty workspace");
  pool.set_capture_mode(false);
  require(submit(256) == grown, "capture changed eager workspace");

  current_context = &alternate_owner;
  trace.clear();
  require(submit(256) != grown && trace == "aq", "contexts shared an allocation");
  current_context = &owner;
  live.erase(pool.Ensure(&stream, 0).buf); // The zero-byte sentinel owns no memory.
  context_error = 105;
  fail(256, "105", "");
  context_error = 0;
  require(submit(128, "temp") != grown, "two slots shared mutable workspace");
  require(pool.Ensure(&stream, 257).capacity == next_capacity,
          "workspace growth changed the provider's allocation policy");
  require(live.count(grown), "growth freed a captured generation");
}

int main(int argc, char **) try {
  have_ri = argc == 1;
  check_pool<infini::ops::frozen_ascend::WorkspacePool, false>(257);
  require(live.size() == 1 && trace.substr(trace.size() - 4) == "dfff",
          "destructor did not finish the device before freeing its own arenas");
  live.clear(); // Simulate CANN teardown of the alternate context.
  check_pool<infini::ops::ascend::WorkspacePool, true>(384);
  require(live.size() == 1, "pinned workspace destructor differed");
  std::cout << "PASS both Release pool paths, RI=" << have_ri << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
