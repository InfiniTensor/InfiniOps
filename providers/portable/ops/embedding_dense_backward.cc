#include <infini/ops/contracts/embedding_dense_backward.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::EmbeddingDenseBackward> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &ids = f[a.indices], &dy = f[a.grad_output], &dw = f[a.grad_weight];
    const auto width = a.grad_weight.size(1);
    std::vector<float> sums(dw.size());
    std::map<Index, std::size_t> counts;
    if (v.scale_grad_by_freq)
      for (std::size_t i = 0; i < ids.size(); ++i)
        ++counts[ids[i]];
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const Index id = ids[i];
      if (id == v.padding_idx)
        continue;
      if (id < 0 || std::size_t(id) >= a.grad_weight.size(0))
        throw std::out_of_range("embedding row");
      for (std::size_t j = 0; j < width; ++j)
        sums[id * width + j] += float(dy[i * width + j]) / float(v.scale_grad_by_freq ? counts[id] : 1);
    }
    for (std::size_t i = 0; i < dw.size(); ++i)
      dw.set(i, sums[i]);
  }
};
} // namespace
struct portable_embedding_dense_backward final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::EmbeddingDenseBackward, Logic>(registry, "embedding_dense_backward");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_embedding_dense_backward)
