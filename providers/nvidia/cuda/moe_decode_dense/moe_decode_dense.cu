#include <infini/ops/contracts/moe_decode_dense.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::moe_decode_dense;
using Op = contracts::MoeDecodeDense;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.hidden.size(0) > INT32_MAX || a.hidden.size(1) % 256 || a.w2.size(2) % 256 ||
        a.topk_ids.size(1) > 32 || a.hidden.size(1) > 48*1024 / a.hidden.element_size() ||
        a.w2.size(2) > UINT16_MAX*kWarps)
      return Support::No("MoeDecodeDense exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &a) {
    return a.topk_ids.numel() * a.w2.size(2) * a.hidden.element_size();
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &, void *workspace) {
    if (!a.hidden.numel()) return;
    if (reinterpret_cast<uintptr_t>(workspace) % a.hidden.element_size())
      throw std::invalid_argument("misaligned projection workspace");
    for (auto *t : {&a.hidden, &a.w13, &a.w2, &a.topk_weights, &a.topk_ids, &a.out}) {
      auto x = reinterpret_cast<uintptr_t>(workspace), y = reinterpret_cast<uintptr_t>(t->data());
      if (t->numel() && (x < y ? y-x < bytes(a) : x-y < t->numel()*t->element_size()))
        throw std::invalid_argument("projection workspace overlaps tensor data");
    }
    const auto tokens = a.hidden.size(0), hidden = a.hidden.size(1), inner = a.w2.size(2);
    const auto topk = a.topk_ids.size(1), experts = a.w13.size(0);
    dispatch<true>(a.hidden.dtype(), [&](auto tag) {
      using T = decltype(tag);
      auto run = [&](auto alignment) {
        constexpr bool aligned = decltype(alignment)::value;
        const dim3 activation(tokens, topk, inner / kWarps);
        auto *expert_activations = static_cast<T *>(workspace);
        moe_decode_act_kernel<T, aligned><<<activation, kWarps*32, hidden*sizeof(T), stream>>>(
            expert_activations, in<T>(a.hidden), in<T>(a.w13), in<int>(a.topk_ids), experts, hidden, inner, topk);
        check_status();
        const dim3 combine(tokens, hidden / (kWarps/2));
        auto finish = [&](auto distance) {
          moe_decode_combine_kernel<T, decltype(distance)::value, aligned>
              <<<combine, kWarps*32, 0, stream>>>(out<T>(a.out), expert_activations, in<T>(a.w2),
                  in<float>(a.topk_weights), in<int>(a.topk_ids), experts, hidden, inner, topk);
        };
        if (topk <= 10) finish(std::integral_constant<int, 5>{});
        else finish(std::integral_constant<int, 8>{});
      };
      if (Aligned16(a.hidden.data()) && Aligned16(a.w13.data()) &&
          Aligned16(a.w2.data()) && Aligned16(workspace)) run(std::true_type{});
      else run(std::false_type{});
    });
  }
};

struct nvidia_cuda_moe_decode_dense final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_moe_decode_dense::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.moe_decode_dense");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_moe_decode_dense)
