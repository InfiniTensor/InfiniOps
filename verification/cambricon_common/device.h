#pragma once

#include <cnrt.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cambricon_test {
inline void require(bool condition, const char *reason) {
  if (!condition)
    throw std::runtime_error(reason);
}

inline void check(cnrtRet_t status) {
  if (status != cnrtSuccess)
    throw std::runtime_error("CNRT status " + std::to_string(status));
}

struct Buffer {
  explicit Buffer(std::size_t size) : bytes(size) {
    if (bytes)
      check(cnrtMalloc(&data, bytes));
  }
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (data)
      cnrtFree(data);
  }
  template <class Word> void put(std::vector<Word> &values) {
    require(values.size() * sizeof(Word) == bytes, "storage length mismatch");
    if (bytes)
      check(cnrtMemcpy(data, values.data(), bytes, cnrtMemcpyHostToDev));
  }
  template <class Word> std::vector<Word> get() const {
    std::vector<Word> values(bytes / sizeof(Word));
    if (bytes)
      check(cnrtMemcpy(values.data(), data, bytes, cnrtMemcpyDevToHost));
    return values;
  }
  std::size_t bytes;
  void *data = nullptr;
};

struct Queue {
  Queue() { check(cnrtQueueCreate(&value)); }
  Queue(const Queue &) = delete;
  ~Queue() {
    cnrtQueueSync(value);
    cnrtQueueDestroy(value);
  }
  cnrtQueue_t value = nullptr;
};

inline std::array<unsigned, 4> pci_identity(const char *pci) {
  std::array<unsigned, 4> fields{};
  int used = 0;
  require(std::sscanf(pci, "%x:%x:%x.%x%n", &fields[0], &fields[1], &fields[2],
                      &fields[3], &used) == 4 && used == static_cast<int>(std::string(pci).size()),
          "invalid Cambricon PCI identity");
  return fields;
}

inline void use_isolated_card() {
  unsigned count = 0;
  check(cnrtGetDeviceCount(&count));
  require(count == 1, "expected one visible Cambricon device");
  char pci[64]{};
  check(cnrtDeviceGetPCIBusId(pci, sizeof(pci), 0));
  const auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_PCI");
  require(pci_identity(pci) == pci_identity(expected ? expected : "0000:f1:00.0"),
          "visible device does not match the approved physical Cambricon card");
  check(cnrtSetDevice(0));
}

template <class T> std::vector<T> read_words(std::istream &in, std::size_t count) {
  std::vector<T> values(count);
  for (auto &v : values) {
    std::uint64_t word;
    require(bool(in >> word), "missing storage word");
    v = static_cast<T>(word);
    require(v == word, "storage word out of range");
  }
  return values;
}

} // namespace cambricon_test
