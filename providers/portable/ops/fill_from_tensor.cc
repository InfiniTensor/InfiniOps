#include <infini/ops/contracts/fill_from_tensor.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::FillFromTensor> {
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &out = f[a.out];
    const auto value = f[a.value][0];
    for (std::size_t i = 0; i < out.size(); ++i)
      out.set(i, value);
  }
};
} // namespace
struct portable_fill_from_tensor final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::FillFromTensor, Logic>(registry, "fill_from_tensor");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_fill_from_tensor)
