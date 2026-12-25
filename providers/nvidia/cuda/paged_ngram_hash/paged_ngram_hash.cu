#include <infini/ops/contracts/paged_ngram_hash.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::paged_ngram_hash;
using Op = contracts::PagedNgramHash;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &c) {
    if (c.ngram_size > 8 || a.ids.numel() > size_t(INT32_MAX)*256)
      return Support::No("PagedNgramHash exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.ids.numel()) return;
    PagedNgramHashKernel<256><<<(a.ids.numel()+255)/256, 256, 0, stream>>>(
        out<int64_t>(a.out), in<int64_t>(a.ids), in<int64_t>(a.history), a.state_indices.data(),
        a.state_indices.dtype() == DataType::kInt64, a.history.size(0), in<int64_t>(a.multipliers),
        in<int64_t>(a.vocab_sizes), in<int64_t>(a.vocab_offsets), a.ids.numel(), c.sequence,
        c.eos_token_id, c.ngram_size, c.heads_per_ngram);
  }
};

struct nvidia_cuda_paged_ngram_hash final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_paged_ngram_hash::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.paged_ngram_hash");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_paged_ngram_hash)
