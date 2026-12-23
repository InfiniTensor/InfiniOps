#pragma once

#include <infini/ops/contracts/attention_with_kv_cache_v2.h>
#include <infini/ops/contracts/flash_attn_varlen_func_v2.h>
#include <infini/ops/contracts/reshape_and_cache_flash_v2.h>
#include <climits>

namespace infini::ops::cuda_style::paged {
using Prefill = contracts::FlashAttnVarlenFuncV2;
using Decode = contracts::FlashAttnWithKvcacheV2;
using Write = contracts::ReshapeAndCacheFlashV2;

// All widths must fit one warp's register tile. Keep this launch constraint
// out of the public contracts and the registry.
inline constexpr int lanes = 32, max_per_lane = 32;

struct Layout {
  int heads, kv_heads, rows, batch, block, pages, physical, dk, dv;
  float scale;
  std::ptrdiff_t q_row, q_head, k_block, k_row, k_head, v_block, v_row, v_head,
                 out_row, out_head, table_row;
};
struct Inputs {
  const void *q, *k, *v;
  const int *table, *lengths, *prefix;
  void *out;
};
struct Owner {
  void *context = nullptr;
  unsigned long long id = 0;
};

// Runtime ownership, stream checks and launch syntax are supplied by the
// selected package. One C++ ABI here for typed and compatibility callers.
template<Device::Type Type> struct Runtime {
  static bool current(const Context &, Owner &);
  static void attention(const Context &, const Layout &, Inputs, DataType);
  static void write(const Context &, const Write::Args &);
  static bool capture_safe();
};

template<class Op>
inline const Tensor &keys(const typename Op::Args &a) {
  if constexpr (std::is_same_v<Op, Prefill>) return a.k;
  else return a.k_cache;
}
template<class Op>
inline const Tensor &values(const typename Op::Args &a) {
  if constexpr (std::is_same_v<Op, Prefill>) return a.v;
  else return a.v_cache;
}

template<class Op, Device::Type Type>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &at) {
  Owner owner;
  if (ctx.device.type() != Type || !Runtime<Type>::current(ctx, owner))
    return Support::No("paged attention requires the active device and its own stream");
  if constexpr (std::is_same_v<Op, Write>) {
    if (a.key.stride(2) != 1 || a.value.stride(2) != 1 || a.slot_mapping.stride(0) != 1 ||
        a.key_cache.stride(3) != 1 || a.value_cache.stride(3) != 1 ||
        a.key.size(1) > INT_MAX || a.slot_mapping.size(0) > 65535)
      return Support::No("paged write requires unit inner strides and a bounded launch grid");
  } else {
    const auto &k = keys<Op>(a), &v = values<Op>(a);
    if (a.q.dtype() == DataType::kFloat32 || a.q.size(0) > 65535 ||
        a.q.size(-2) > INT_MAX || a.block_table.size(0) > INT_MAX ||
        k.size(3) > lanes * max_per_lane || v.size(3) > lanes * max_per_lane ||
        k.size(3) % lanes || v.size(3) % lanes ||
        k.stride(3) != 1 || v.stride(3) != 1 || a.q.stride(-1) != 1 ||
        a.out.stride(-1) != 1 || a.block_table.stride(1) != 1 ||
        (at.softmax_scale && std::abs(*at.softmax_scale) > std::numeric_limits<float>::max() / 1.4426950408889634f))
      return Support::No("paged attention exceeds the reduced-precision warp kernel domain");
    if constexpr (std::is_same_v<Op, Prefill>) {
      if (a.cu_seqlens_q.stride(0) != 1 || a.cu_seqlens_k.stride(0) != 1)
        return Support::No("packed attention requires contiguous prefix vectors");
    } else if (a.cache_seqlens.stride(0) != 1)
      return Support::No("paged decode requires contiguous device lengths");
  }
  return Support::Yes();
}

template<class Op, Device::Type Type>
class Plan final : public sdk::Implementation<Op> {
  Owner owner_;
  Layout layout_{};
public:
  Plan(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &at) {
    if (!Runtime<Type>::current(ctx, owner_))
      throw std::invalid_argument("paged attention cannot prepare on a foreign context");
    if constexpr (!std::is_same_v<Op, Write>) {
      const auto &q = a.q, &k = keys<Op>(a), &v = values<Op>(a);
      layout_ = {int(q.size(-2)), int(k.size(2)), int(q.size(0)), int(a.block_table.size(0)),
                 int(k.size(1)), int(a.block_table.size(1)), int(k.size(0)), int(k.size(3)),
                 int(v.size(3)), float(at.softmax_scale.value_or(1.0 / std::sqrt(double(k.size(3))))),
                 q.stride(0), q.stride(-2), k.stride(0), k.stride(1), k.stride(2),
                 v.stride(0), v.stride(1), v.stride(2), a.out.stride(0), a.out.stride(-2),
                 a.block_table.stride(0)};
    }
  }
  bool capture_safe() const override { return Runtime<Type>::capture_safe(); }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) override {
    Owner live;
    if (!Runtime<Type>::current(ctx, live) || owner_.context != live.context || owner_.id != live.id)
      throw std::invalid_argument("paged attention context changed");
    if constexpr (std::is_same_v<Op, Write>) {
      if (a.slot_mapping.size(0)) Runtime<Type>::write(ctx, a);
    } else {
      Inputs x{a.q.data(), keys<Op>(a).data(), values<Op>(a).data(),
               static_cast<const int *>(a.block_table.data()), nullptr, nullptr,
               const_cast<void *>(a.out.data())};
      if constexpr (std::is_same_v<Op, Prefill>) {
        x.prefix = static_cast<const int *>(a.cu_seqlens_q.data());
        x.lengths = static_cast<const int *>(a.cu_seqlens_k.data());
      } else {
        x.lengths = static_cast<const int *>(a.cache_seqlens.data());
      }
      Runtime<Type>::attention(ctx, layout_, x, a.q.dtype());
    }
  }
};

template<class Op, Device::Type Type>
void add(sdk::Registry &r, const std::string &id) {
  r.add<Op>({id, Op::hash, supports<Op, Type>,
     [](const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &at) {
       return std::make_unique<Plan<Op, Type>>(ctx, a, at);
     }, Type});
  r.set_default<Op>(Type, id);
}
} // namespace infini::ops::cuda_style::paged
