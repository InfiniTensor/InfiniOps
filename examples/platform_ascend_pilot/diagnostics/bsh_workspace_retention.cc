#include <acl/acl.h>
#include <dlfcn.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnVarlenFunc;
thread_local bool fail_next_ops_record = false;
thread_local std::size_t ops_stream_waits = 0;

struct Allocations {
  std::mutex mutex;
  std::map<void *, std::size_t> live;
  std::size_t allocated = 0;
  std::size_t freed = 0;
};

Allocations &allocations() {
  // The allocator hook remains callable from SDK static destructors.
  static auto *stats = new Allocations;
  return *stats;
}

bool called_by_ops(void *caller) {
  Dl_info info{};
  if (!dladdr(caller, &info) || !info.dli_fname)
    return false;
  const std::string_view path(info.dli_fname);
  return path.substr(path.find_last_of('/') + 1) == "libinfiniops.so";
}

void check(aclError code, const char *what) {
  if (code != ACL_SUCCESS)
    throw std::runtime_error(std::string(what) + " failed (" + std::to_string(code) + ")");
}

std::size_t record(const char *stage) {
  std::size_t free_hbm = 0, total_hbm = 0;
  check(aclrtGetMemInfo(ACL_HBM_MEM, &free_hbm, &total_hbm), "measure HBM");
  auto &stats = allocations();
  const std::lock_guard<std::mutex> lock(stats.mutex);
  std::cout << stage << " alloc_calls=" << stats.allocated << " free_calls=" << stats.freed
            << " live_allocations=" << stats.live.size() << " live_sizes=";
  std::vector<std::size_t> sizes;
  for (const auto &allocation : stats.live)
    sizes.push_back(allocation.second);
  std::sort(sizes.begin(), sizes.end());
  for (const auto size : sizes)
    std::cout << size << ',';
  std::cout << " free_hbm=" << free_hbm << " total_hbm=" << total_hbm << '\n';
  return stats.allocated;
}

struct Buffer {
  void *data = nullptr;
  explicit Buffer(std::size_t bytes) {
    check(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate fixture tensor");
  }
  ~Buffer() { aclrtFree(data); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  template <class Container> void upload(const Container &payload) {
    const auto bytes = payload.size() * sizeof(typename Container::value_type);
    check(aclrtMemcpy(data, bytes, payload.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload fixture tensor");
  }
};

void check_event_retirement() {
  constexpr std::size_t bytes = 20316160;
  std::size_t available_before = 0, total = 0;
  check(aclrtGetMemInfo(ACL_HBM_MEM, &available_before, &total), "measure before event fixture");
  void *scratch = nullptr;
  aclrtStream stream = nullptr;
  aclrtEvent done = nullptr;
  check(aclrtMalloc(&scratch, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate event fixture");
  check(aclrtCreateStream(&stream), "create event fixture stream");
  check(aclrtCreateEvent(&done), "create scratch completion event");
  check(aclrtMemsetAsync(scratch, bytes, 0x5a, bytes, stream), "submit scratch write");
  check(aclrtRecordEvent(done, stream), "record last scratch use");
  check(aclrtDestroyStream(stream), "destroy stream before scratch retirement");
  check(aclrtSynchronizeEvent(done), "wait using event after stream destruction");
  aclrtEventRecordedStatus completion{};
  check(aclrtQueryEventStatus(done, &completion), "query scratch completion in owner context");
  if (completion != ACL_EVENT_RECORDED_STATUS_COMPLETE)
    throw std::runtime_error("scratch completion event did not finish");
  std::uint8_t first = 0;
  check(aclrtMemcpy(&first, sizeof(first), scratch, sizeof(first), ACL_MEMCPY_DEVICE_TO_HOST),
        "check last scratch write");
  if (first != 0x5a)
    throw std::runtime_error("scratch work did not finish");
  std::size_t available_pending_free = 0;
  check(aclrtGetMemInfo(ACL_HBM_MEM, &available_pending_free, &total), "measure before scratch free");
  check(aclrtFree(scratch), "retire completed scratch");
  check(aclrtDestroyEvent(done), "destroy scratch completion event");
  std::size_t available_after = 0;
  check(aclrtGetMemInfo(ACL_HBM_MEM, &available_after, &total), "measure after retirement");
  std::cout << "event_retired_without_live_stream bytes=" << bytes
            << " free_hbm_before=" << available_before
            << " free_hbm_before_free=" << available_pending_free
            << " free_hbm_after=" << available_after << '\n';
}
} // namespace

extern "C" aclError aclrtMalloc(void **pointer, std::size_t bytes, aclrtMemMallocPolicy policy) {
  static const auto allocate = reinterpret_cast<decltype(&aclrtMalloc)>(dlsym(RTLD_NEXT, "aclrtMalloc"));
  if (!allocate)
    std::abort();
  const auto result = allocate(pointer, bytes, policy);
  if (result == ACL_SUCCESS && called_by_ops(__builtin_return_address(0))) {
    auto &stats = allocations();
    const std::lock_guard<std::mutex> lock(stats.mutex);
    ++stats.allocated;
    stats.live.emplace(*pointer, bytes);
  }
  return result;
}

extern "C" aclError aclrtFree(void *pointer) {
  static const auto release = reinterpret_cast<decltype(&aclrtFree)>(dlsym(RTLD_NEXT, "aclrtFree"));
  if (!release)
    std::abort();
  const auto result = release(pointer);
  if (result == ACL_SUCCESS) {
    auto &stats = allocations();
    const std::lock_guard<std::mutex> lock(stats.mutex);
    stats.freed += stats.live.erase(pointer);
  }
  return result;
}

extern "C" aclError aclrtRecordEvent(aclrtEvent event, aclrtStream stream) {
  if (fail_next_ops_record && called_by_ops(__builtin_return_address(0))) {
    fail_next_ops_record = false;
    return ACL_ERROR_INVALID_PARAM;
  }
  static const auto record_event =
      reinterpret_cast<decltype(&aclrtRecordEvent)>(dlsym(RTLD_NEXT, "aclrtRecordEvent"));
  if (!record_event)
    std::abort();
  return record_event(event, stream);
}

extern "C" aclError aclrtSynchronizeStream(aclrtStream stream) {
  static const auto wait =
      reinterpret_cast<decltype(&aclrtSynchronizeStream)>(dlsym(RTLD_NEXT, "aclrtSynchronizeStream"));
  if (!wait)
    std::abort();
  if (called_by_ops(__builtin_return_address(0)))
    ++ops_stream_waits;
  return wait(stream);
}

int main(int argc, char **argv) {
  try {
    const auto option = argc == 3 ? std::string_view(argv[2]) : std::string_view{};
    const bool inject_error = option == "--inject-record-error";
    const bool expect_reuse = option == "--expect-reuse" || inject_error;
    if (argc != 2 && !expect_reuse)
      throw std::invalid_argument(
          "usage: bsh_workspace_retention <admitted logical device> "
          "[--expect-reuse|--inject-record-error]");
    const int ordinal = std::stoi(argv[1]);
    const Device device(Device::Type::kAscend, ordinal);
    check(aclInit(nullptr), "initialize CANN");
    check(aclrtSetDevice(ordinal), "use admitted device");
    {
      constexpr std::size_t heads = 2, width = 64, row = heads * width, guard = 4;
      Buffer q(3 * row * 2), k(4 * row * 2), v(4 * row * 2), out((3 * row + guard) * 2);
      Buffer q_prefix(3 * 4), k_prefix(3 * 4);
      q.upload(std::vector<std::uint16_t>(3 * row));
      k.upload(std::vector<std::uint16_t>(4 * row));
      std::vector<std::uint16_t> values(4 * row);
      const std::array<std::uint16_t, 4> levels{0x3c00, 0x4200, 0x4500, 0x4700};
      for (std::size_t i = 0; i < levels.size(); ++i)
        std::fill_n(values.begin() + i * row, row, levels[i]);
      v.upload(values);
      q_prefix.upload(std::array<std::int32_t, 3>{0, 2, 3});
      k_prefix.upload(std::array<std::int32_t, 3>{0, 3, 4});
      const std::vector<std::uint16_t> poison(3 * row + guard, 0x3aa0);
      auto expected = poison;
      std::fill_n(expected.begin(), row, std::uint16_t{0x4000});
      std::fill_n(expected.begin() + row, row, levels[1]);
      std::fill_n(expected.begin() + 2 * row, row, levels[3]);
      const std::optional<Tensor> none;
      const Contract::Args args{
          Tensor(q.data, {3, heads, width}, DataType::kFloat16, device),
          Tensor(k.data, {4, heads, width}, DataType::kFloat16, device),
          Tensor(v.data, {4, heads, width}, DataType::kFloat16, device),
          Tensor(q_prefix.data, {3}, DataType::kInt32, device),
          Tensor(k_prefix.data, {3}, DataType::kInt32, device),
          Tensor(out.data, {3, heads, width}, DataType::kFloat16, device),
          none, none, none};
      const Contract::Attrs attrs{2, 3, std::nullopt, true, {-1, -1}};
      Context context(device);
      aclrtStream stable = nullptr;
      check(aclrtCreateStream(&stable), "create stable stream");
      context.stream = stable;
      auto plan = sdk::global_registry().prepare<Contract>(context, args, attrs);
      if (plan.provider_id().find("pilot.ascend.cann82.flash_attn_varlen_bsh.0:") != 0)
        throw std::runtime_error("unexpected BSH provider");
      const auto run = [&](aclrtStream stream, bool fail_record = false) {
        context.stream = stream;
        out.upload(poison);
        const auto waits_before = ops_stream_waits;
        fail_next_ops_record = fail_record;
        bool reported_error = false;
        try {
          plan.run(context, args);
        } catch (const std::runtime_error &error) {
          const auto expected_error = "record BSH scratch completion failed (" +
                                      std::to_string(ACL_ERROR_INVALID_PARAM) + ")";
          if (!fail_record || fail_next_ops_record ||
              std::string_view(error.what()).find(expected_error) == std::string_view::npos)
            throw;
          reported_error = true;
        }
        if (fail_record && (!reported_error || ops_stream_waits != waits_before + 2))
          throw std::runtime_error("failed event was not reported after draining the submitting stream");
        check(aclrtSynchronizeStream(stream), "wait for BSH");
        std::vector<std::uint16_t> actual(expected.size());
        const auto bytes = actual.size() * sizeof(actual.front());
        check(aclrtMemcpy(actual.data(), bytes, out.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read BSH output");
        if (actual != expected)
          throw std::runtime_error("BSH output or guard changed");
      };
      run(stable);
      const auto warm = record("steady_warm");
      for (int i = 0; i < 4; ++i)
        run(stable);
      if (record("steady_reused") != warm)
        throw std::runtime_error("stable stream allocated after warming");
      std::array<aclrtStream, 4> transient{};
      for (auto &stream : transient)
        check(aclrtCreateStream(&stream), "create distinct concurrent stream");
      record("streams_created");
      for (auto stream : transient)
        run(stream);
      const auto transient_allocations = record("streams_used");
      for (auto stream : transient)
        check(aclrtDestroyStream(stream), "destroy completed stream");
      record("streams_destroyed");
      run(stable);
      check(aclrtDestroyStream(stable), "destroy stable stream");
      record("stable_destroyed");
      if (expect_reuse) {
        if (!warm || transient_allocations != warm)
          throw std::runtime_error("fresh streams did not reuse the completed BSH scratch");
        aclrtContext initial = nullptr;
        check(aclrtGetCurrentContext(&initial), "remember fixture context");
        for (int i = 0; i < 2; ++i) {
          aclrtContext submitter = nullptr;
          aclrtStream stream = nullptr;
          check(aclrtCreateContext(&submitter, ordinal), "create fresh BSH submitter context");
          check(aclrtCreateStream(&stream), "create fresh BSH submitter stream");
          run(stream);
          check(aclrtDestroyStream(stream), "destroy fresh BSH submitter stream");
          check(aclrtDestroyContext(submitter), "destroy fresh BSH submitter context");
          check(aclrtSetCurrentContext(initial), "restore fixture context");
        }
        if (record("contexts_destroyed") != warm)
          throw std::runtime_error("fresh same-device contexts did not reuse BSH scratch");
        std::cout << "BSH_COMPLETED_SCRATCH_REUSED_ACROSS_STREAMS_AND_CONTEXTS\n";
      }
      if (inject_error) {
        aclrtStream stream = nullptr;
        check(aclrtCreateStream(&stream), "create BSH failure-injection stream");
        run(stream, true);
        run(stream);
        check(aclrtDestroyStream(stream), "destroy BSH failure-injection stream");
        if (record("record_error_recovered") != warm)
          throw std::runtime_error("successfully drained BSH scratch was not reusable");
        std::cout << "BSH_RECORD_ERROR_REPORTED_AND_SCRATCH_REUSED_AFTER_DRAIN\n";
      }
      check_event_retirement();
    }
    // Let the process drain the SDK's private global pool in its usual order.
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
