#include <acl/acl.h>

#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

namespace {
void check(aclError status, const char *operation) {
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed (" +
                             std::to_string(status) + ")");
}

void inspect(const char *label, aclrtStream stream, const void *device_prefix,
             std::int32_t &host_prefix) {
  aclrtContext current = nullptr;
  std::int32_t device = -1, id = -1;
  aclrtStreamStatus stream_status{};
  check(aclrtGetCurrentContext(&current), "read current context");
  check(aclrtGetDevice(&device), "read current device");
  const auto query_status = aclrtStreamQuery(stream, &stream_status);
  const auto id_status = aclrtStreamGetId(stream, &id);
  host_prefix = -1;
  const auto copy_status = aclrtMemcpyAsync(&host_prefix, sizeof(host_prefix),
                                            device_prefix, sizeof(host_prefix),
                                            ACL_MEMCPY_DEVICE_TO_HOST, stream);
  const auto wait_status = copy_status == ACL_SUCCESS
                               ? aclrtSynchronizeStream(stream)
                               : copy_status;
  std::cout << label << " device=" << device << " context=" << current
            << " query_rc=" << query_status << " id_rc=" << id_status
            << " stream_id=" << id << " copy_rc=" << copy_status
            << " wait_rc=" << wait_status << " host_prefix=" << host_prefix
            << '\n';
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: bsh_stream_ownership <admitted logical device>\n";
    return 2;
  }
  try {
    const int device = std::stoi(argv[1]);
    check(aclInit(nullptr), "initialize CANN");
    check(aclrtSetDevice(device), "set admitted device");
    aclrtContext default_context = nullptr, owner = nullptr, other = nullptr;
    aclrtStream stream = nullptr;
    check(aclrtGetCurrentContext(&default_context), "read default context");
    check(aclrtCreateContext(&owner, device), "create owner context");
    check(aclrtCreateStream(&stream), "create owner stream");
    void *prefix = nullptr;
    check(aclrtMalloc(&prefix, sizeof(std::int32_t), ACL_MEM_MALLOC_NORMAL_ONLY),
          "allocate private prefix");
    const std::int32_t expected = 37;
    check(aclrtMemcpy(prefix, sizeof(expected), &expected, sizeof(expected),
                      ACL_MEMCPY_HOST_TO_DEVICE), "upload prefix");

    std::int32_t host_prefix = -1;
    inspect("owner", stream, prefix, host_prefix);
    if (host_prefix != expected)
      throw std::runtime_error("owner prefix read failed");
    check(aclrtCreateContext(&other, device), "create separate context");
    if (owner == other)
      throw std::runtime_error("expected two native contexts");
    // Keep the host allocation alive until the owner has drained its stream.
    inspect("foreign", stream, prefix, host_prefix);
    check(aclrtSetCurrentContext(owner), "restore owner context");
    check(aclrtSynchronizeStream(stream), "drain any accepted foreign copy");
    inspect("restored", stream, prefix, host_prefix);
    if (host_prefix != expected)
      throw std::runtime_error("restored owner prefix read failed");

    std::map<std::uintptr_t, std::int32_t> stream_ids;
    unsigned reused_addresses = 0, reused_address_ids = 0;
    for (int i = 0; i < 32; ++i) {
      aclrtStream transient = nullptr;
      check(aclrtCreateStream(&transient), "create transient stream");
      std::int32_t id = -1;
      check(aclrtStreamGetId(transient, &id), "read transient stream ID");
      const auto address = reinterpret_cast<std::uintptr_t>(transient);
      const auto entry = stream_ids.find(address);
      if (entry != stream_ids.end()) {
        ++reused_addresses;
        if (entry->second == id)
          ++reused_address_ids;
      }
      stream_ids[address] = id;
      check(aclrtDestroyStream(transient), "destroy transient stream");
    }
    std::cout << "iterations=32 pointer_reuses=" << reused_addresses
              << " pointer_and_id_reuses=" << reused_address_ids << '\n';
    check(aclrtFree(prefix), "release private prefix");
    check(aclrtDestroyStream(stream), "destroy owner stream");
    check(aclrtDestroyContext(owner), "destroy owner context");
    check(aclrtSetCurrentContext(other), "restore separate context");
    check(aclrtDestroyContext(other), "destroy separate context");
    check(aclrtSetCurrentContext(default_context), "restore default context");
    check(aclrtResetDevice(device), "release process device reference");
    check(aclFinalize(), "finalize CANN");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
