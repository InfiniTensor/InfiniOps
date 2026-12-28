#pragma once
#include "device.h"

// Bound the launch parameter size while amortizing submission over a list.
// The contract forbids cross-entry dependencies, even with in-place inputs.
struct BangList {
  static constexpr int capacity = 8;
  struct Entry {
    float *self;
    const float *other, *third;
    int count;
  } entries[capacity];
  int size;
  float alpha;
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
template<class Op, int inputs, bool read_self>
__mlu_global__ void list_kernel(BangList list) {
  constexpr int tile = 256;
  __nram__ float x[tile], y[tile], z[tile];
  for (int j = 0; j < list.size; ++j) {
    const auto &entry = list.entries[j];
    for (int first = taskId * tile; first < entry.count; first += taskDim * tile) {
      const int n = entry.count - first < tile ? entry.count - first : tile;
      if constexpr (read_self) __memcpy(x, entry.self + first, n * sizeof(float), GDRAM2NRAM);
      if constexpr (inputs >= 1) __memcpy(y, entry.other + first, n * sizeof(float), GDRAM2NRAM);
      if constexpr (inputs >= 2) __memcpy(z, entry.third + first, n * sizeof(float), GDRAM2NRAM);
      for (int i = 0; i < n; ++i)
        x[i] = Op::apply(read_self ? x[i] : 0.f, inputs >= 1 ? y[i] : 0.f,
                         inputs >= 2 ? z[i] : 0.f, list.alpha);
      __memcpy(entry.self + first, x, n * sizeof(float), NRAM2GDRAM);
    }
  }
}
} // namespace
#else
namespace {
template<class C> struct ListKernel : sdk::Implementation<C> {
  static constexpr auto domain_role = sdk::DomainRole::Standalone;
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  using List = std::vector<Tensor>;
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!active_queue(ctx)) return Support::No("requires an active MLU queue");
    for (const auto &t : a.self)
      if (t.numel() > INT32_MAX / 2) return Support::No("list entry exceeds int32 indexing");
    return Support::Yes();
  }

  static void submit(const Context &ctx, const Args &a, float alpha,
                     const List *other, const List *third, void (*launch)(BangList, cnrtQueue_t)) {
    BangList list{};
    list.alpha = alpha;
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    for (std::size_t i = 0; i < a.self.size(); ++i) {
      const auto &x = a.self[i];
      if (!x.numel()) continue;
      list.entries[list.size++] = {static_cast<float *>(output_of(x)),
          other ? static_cast<const float *>((*other)[i].data()) : nullptr,
          third ? static_cast<const float *>((*third)[i].data()) : nullptr, int(x.numel())};
      if (list.size == BangList::capacity) {
        launch(list, queue);
        list.size = 0;
      }
    }
    if (list.size) launch(list, queue);
  }
};
} // namespace
#endif
