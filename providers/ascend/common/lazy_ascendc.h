#pragma once

#include <acl/acl.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace infini::ops::ascend::cann91 {
namespace lazy {

struct File {
  int fd;
  explicit File(const std::string &path) : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)) {
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode)) {
      if (fd >= 0) close(fd);
      throw std::runtime_error("Cannot open AscendC library: " + path);
    }
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
  ~File() { close(fd); }
};

inline std::string digest(int fd) {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> state(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!state || EVP_DigestInit_ex(state.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("Cannot initialize AscendC library digest");
  std::array<unsigned char, 32768> buffer;
  while (true) {
    const auto n = read(fd, buffer.data(), buffer.size());
    if (n == 0) break;
    if (n < 0 || EVP_DigestUpdate(state.get(), buffer.data(), n) != 1)
      throw std::runtime_error("Cannot read AscendC library");
  }
  unsigned char hash[EVP_MAX_MD_SIZE];
  unsigned int count = 0;
  if (EVP_DigestFinal_ex(state.get(), hash, &count) != 1 || count != 32)
    throw std::runtime_error("Cannot finalize AscendC library digest");
  constexpr char hex[] = "0123456789abcdef";
  std::string result;
  for (unsigned i = 0; i < count; ++i) {
    result += hex[hash[i] >> 4];
    result += hex[hash[i] & 15];
  }
  return result;
}

// Use the provider's actual location. No SDK search path or working directory.
inline std::string sibling(const char *name) {
  static const char anchor = 0;
  Dl_info info{};
  if (!dladdr(&anchor, &info) || !info.dli_fname || *info.dli_fname != '/' || std::strchr(name, '/'))
    throw std::runtime_error("Cannot locate AscendC provider");
  std::string path(info.dli_fname);
  return path.substr(0, path.rfind('/') + 1) + name;
}

// A previously loaded object can retain an old /proc/self/fd/N name after
// N has been recycled. Check the executable mapping, not the current pathname.
inline bool mapped(const void *fn, const struct stat &st) {
  std::ifstream maps("/proc/self/maps");
  const auto address = reinterpret_cast<std::uintptr_t>(fn);
  std::string line;
  while (std::getline(maps, line)) {
    unsigned long lo, hi, inode;
    unsigned int maj, min;
    char mode[5];
    if (std::sscanf(line.c_str(), "%lx-%lx %4s %*s %x:%x %lu", &lo, &hi, mode,
                    &maj, &min, &inode) == 6 && address >= lo && address < hi)
      return mode[2] == 'x' && inode == st.st_ino && makedev(maj, min) == st.st_dev;
  }
  return false;
}

struct Library {
  File file;
  void *handle;
  struct stat identity{};
  std::map<std::string, void *> launchers;

  bool unchanged() const {
    struct stat now{};
    return fstat(file.fd, &now) == 0 && identity.st_size == now.st_size &&
           identity.st_ctim.tv_sec == now.st_ctim.tv_sec &&
           identity.st_ctim.tv_nsec == now.st_ctim.tv_nsec;
  }

  Library(const std::string &path, const std::string &pin) : file(path) {
    if (fstat(file.fd, &identity) || digest(file.fd) != pin || !unchanged())
      throw std::runtime_error("AscendC library digest mismatch: " + path);
    // Load exactly the file we hashed. Retain the descriptor so a later load
    // cannot reuse the same /proc pathname for another kernel.
    const auto pinned = "/proc/self/fd/" + std::to_string(file.fd);
    handle = dlopen(pinned.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error("Cannot load " + path + ": " + dlerror());
  }
  void *lookup(const char *symbol) {
    if (auto it = launchers.find(symbol); it != launchers.end()) return it->second;
    void *fn = dlsym(handle, symbol);
    if (!fn || !mapped(fn, identity) || !unchanged())
      throw std::runtime_error(std::string("Missing or foreign AscendC launcher: ") + symbol);
    launchers.emplace(symbol, fn);
    return fn;
  }
};

// Vendor registration is process-wide. Keep one reference per kernel library
// for process lifetime, including after individual plans or streams retire.
inline void *lookup(const char *name, const char *pin, const char *symbol) {
  using Key = std::pair<std::string, std::string>;
  static std::mutex mutex;
  static auto *libraries = new std::map<Key, Library>;
  const Key key{sibling(name), pin};
  std::lock_guard<std::mutex> lock(mutex);
  return libraries->try_emplace(key, key.first, key.second).first->second.lookup(symbol);
}
} // namespace lazy

// Called only during plan preparation after Binding::require validated the
// context, stream identity and chip. Never register kernels during capture.
template <typename Fn>
Fn resolve(const char *name, const char *pin, const char *symbol, aclrtStream stream) {
  aclmdlRICaptureStatus status{};
  aclmdlRI graph = nullptr;
  if (!stream || aclmdlRICaptureGetInfo(stream, &status, &graph) != ACL_SUCCESS ||
      status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
    throw std::runtime_error("AscendC plan preparation requires a non-capturing stream");
  return reinterpret_cast<Fn>(lazy::lookup(name, pin, symbol));
}
} // namespace infini::ops::ascend::cann91
