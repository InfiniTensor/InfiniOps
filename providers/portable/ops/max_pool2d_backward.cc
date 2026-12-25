#include <infini/ops/contracts/max_pool2d_backward.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::MaxPool2dBackward> {
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &dx = f[a.grad_input], &dy = f[a.grad_out], &ids = f[a.indices];
    const auto in = a.input.size(-2) * a.input.size(-1), out = a.grad_out.size(-2) * a.grad_out.size(-1);
    std::vector<Real> acc(dx.size());
    for (std::size_t i = 0; i < dy.size(); ++i) {
      const Index id = ids[i];
      if (id < 0 || std::size_t(id) >= in)
        throw std::out_of_range("max pool index");
      acc.at(i / out * in + id) += dy[i];
    }
    for (std::size_t i = 0; i < dx.size(); ++i)
      dx.set(i, acc[i]);
  }
};
} // namespace
struct portable_max_pool2d_backward final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::MaxPool2dBackward, Logic>(registry, "max_pool2d_backward");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_max_pool2d_backward)
