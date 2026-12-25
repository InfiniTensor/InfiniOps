#include "../../paged.h"

void launch_bang_attention_paged_decode_cpu_control_strided(BangPaged, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
void launch_bang_attention_paged_decode_cpu_control_strided(BangPaged a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  paged_attention<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/attention_paged_decode_cpu_control.h>
namespace {
struct Native final : Numeric<contracts::FlashPagedDecodeCpuControl> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU FlashPagedDecodeCpuControl exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return active_queue(ctx) && a.k_cache.size(3) <= 1024 && a.v_cache.size(3) <= 1024 &&
           a.block_table.numel() <= 128 && a.q.size(0) <= 16 &&
           a.q.IsContiguous() && a.k_cache.IsContiguous() && a.v_cache.IsContiguous() &&
           a.out.IsContiguous() && a.q.numel() <= (1u<<22) && a.k_cache.numel() <= (1u<<22);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangPaged desc{};
    desc.q = array_of(a.q);
    desc.k = array_of(a.k_cache);
    desc.v = array_of(a.v_cache);
    desc.out = array_of(a.out);
    desc.rows = int(a.q.size(0));
    desc.batch = int(a.block_table.size(0));
    desc.heads = int(a.q.size(-2));
    desc.page_count = int(a.block_table.size(1));
    desc.scale = float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(-1)))));
    // The contract uses authoritative CPU control data. Copy only the live
    // prefix into the launch parameters; device tensors remain resident.
    const auto *lengths = static_cast<const int *>(a.cache_seqlens.data());
    const auto *pages = static_cast<const int *>(a.block_table.data());
    for (int b = 0; b < desc.batch; ++b) {
      desc.host_length[b] = lengths[b];
      for (int j = 0; j*desc.k.shape[1] < lengths[b]; ++j)
        desc.host_pages[b*desc.page_count+j] = pages[b*desc.page_count+j];
    }
    launch_bang_attention_paged_decode_cpu_control_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
