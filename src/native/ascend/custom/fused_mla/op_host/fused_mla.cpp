#include <ATen/core/dispatch/Dispatcher.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>

#include "torch/ascend/decode_context.hpp"
#include <infini/operator_call_instantiations.h>

namespace infini::ops::ascend310p {
namespace op = at_npu::native::custom_ops;
T rotate(T x, T c, T s) {
  auto parts = x.to(at::kFloat).chunk(2, -1);
  return at::cat({parts[0] * c - parts[1] * s, parts[1] * c + parts[0] * s}, -1)
      .to(at::kHalf);
}
T batch_mm(T x, T y) {
  auto z = at::empty({x.size(0), x.size(1), y.size(2)}, x.options());
  at::baddbmm_out(z, z, x, y, 0, 1);
  return z;
}
// ATB operators are registered by torch_npu. The dispatcher runs entirely
// in the rank thread, without calling a Python model or acquiring the GIL.
void atb(const char *name, c10::Stack args) {
  c10::Dispatcher::singleton().findSchemaOrThrow(name, "").callBoxed(&args);
}

extern "C" uint32_t aclrtlaunch_fused_mla(uint32_t, aclrtStream, void *, void *,
                                          void *, void *, void *, void *,
                                          void *, void *, void *, int64_t,
                                          int64_t);
T mla_attention(T q, T lat, T pe, T wkv, T wk, T wv, Cache &kv, const Step &p) {
  const int n = p.b * p.t;
  const auto capacity = kv.key.size(1);
  T errors;
  if (plan != Standard && p.t == 1) {
    const int b = p.b;
    TORCH_CHECK((plan == SmallBatch && (b == 1 || b == 4)) ||
                    (plan == LargeBatch && b == 16),
                "bad MLA batch");
    CheckTensor(q, at::kHalf, {b, 40, 96}, "MLA query");
    CheckTensor(lat, at::kHalf, {b, 256}, "MLA latent");
    CheckTensor(pe, at::kHalf, {b, 32}, "MLA PE", false);
    CheckTensor(p.c, at::kFloat, {b, 1, 16}, "MLA phase", false);
    CheckTensor(p.s, at::kFloat, {b, 1, 16}, "MLA rotary sine", false);
    TORCH_CHECK(
        p.c.is_alias_of(p.s) &&
            p.s.storage_offset() == p.c.storage_offset() + 16 &&
            p.s.stride(2) == 1 &&
            (b == 1 || (p.c.stride(0) == 32 && p.s.stride(0) == 32)) &&
            p.c.stride(2) == 1 && pe.stride(0) >= 32 &&
            p.c.storage_offset() + 32 * b <=
                static_cast<int64_t>(p.c.storage().nbytes() / sizeof(float)),
        "bad rotary storage");
    if (kv.value.defined()) {
      CheckTensor(p.slots, at::kInt, {b}, "paged slots");
      CheckTensor(kv.key, at::kHalf, {b * 3, 240, 128, 16}, "paged keys");
      CheckTensor(kv.value, at::kHalf, kv.key.sizes(), "paged values");
      // NZ tensors must own independent storage, including padded tiles.
      const auto k = reinterpret_cast<uintptr_t>(kv.key.data_ptr());
      const auto v = reinterpret_cast<uintptr_t>(kv.value.data_ptr());
      TORCH_CHECK(!kv.key.is_alias_of(kv.value) &&
                      (k < v ? v - k : k - v) >= kv.key.nbytes(),
                  "paged keys and values must have separate storage");
      TORCH_CHECK(op::get_npu_format(kv.key) == 29 &&
                      op::get_npu_format(kv.value) == 29,
                  "paged cache requires NZ");
      if (wkv.size(0) == 5120)
        CheckTensor(wkv, at::kHalf, {5120, 256}, "KV projection");
      else
        CheckTensor(wkv, at::kHalf, {b, 5120}, "projected KV");
    } else {
      TORCH_CHECK(plan == LargeBatch, "compressed MLA requires LargeBatch");
      CheckTensor(p.ix, at::kInt, {b}, "compressed slots");
      CheckTensor(kv.key, at::kHalf, {b, 256, 288}, "compressed cache");
    }
    errors = SlotErrors();
  }
  if (plan != Standard && p.t == 1 && kv.value.defined()) {
    auto kvpair = wkv.size(1) == 5120 ? wkv : gemm(lat, wkv);
    T query = at::empty_like(q), out = at::empty_like(q);
    TORCH_CHECK(q.is_contiguous() && kvpair.is_contiguous() &&
                    pe.stride(1) == 1 && (p.b == 1 || p.c.stride(0) == 32),
                "bad QKV strides");
    TORCH_CHECK(
        aclrtlaunch_fused_mla(
            8, c10_npu::getCurrentNPUStream().stream(), q.data_ptr(),
            kvpair.data_ptr(), pe.data_ptr(), p.c.data_ptr(),
            p.slots.data_ptr(), query.data_ptr(), kv.key.data_ptr(),
            kv.value.data_ptr(), errors.data_ptr(), p.b, pe.stride(0)) == 0,
        "failed to launch fused MLA");
    FinishSlots(errors);
    atb("atb::_npu_paged_attention",
        {query, kv.key, kv.value, 40, 40, 1 / std::sqrt(96.), p.blocks, p.lens,
         out, c10::IValue()});
    return out.narrow(2, 0, 64).contiguous().view({n, 2560});
  }
  T qr, kr;
  const bool fused_cache =
      plan == LargeBatch && p.t == 1 && !kv.value.defined();
  if (fused_cache) {
    TORCH_CHECK(capacity == 256 && q.is_contiguous() && lat.is_contiguous() &&
                    pe.stride(0) > 0 && pe.stride(1) == 1 &&
                    p.c.stride(0) == 32,
                "unexpected compressed cache or projection layout");
    qr = at::empty({n, 40, 32}, q.options());
    // Negative stride asks the kernel for the rotated query suffix
    // and a direct latent/rotary write into the per-row cache.
    TORCH_CHECK(
        aclrtlaunch_fused_mla(8, c10_npu::getCurrentNPUStream().stream(),
                              q.data_ptr(), lat.data_ptr(), pe.data_ptr(),
                              p.c.data_ptr(), p.ix.data_ptr(), qr.data_ptr(),
                              kv.key.data_ptr(), kv.key.data_ptr(),
                              errors.data_ptr(), p.b, -pe.stride(0)) == 0,
        "failed to launch compressed MLA");
    FinishSlots(errors);
  } else {
    qr = rotate(q.narrow(2, 64, 32), p.c, p.s);
    kr = rotate(pe.view({n, 1, 32}), p.c, p.s);
  }
  T value;
  if (!kv.value.defined() && !fused_cache) {
    T key = at::cat({lat, kr.view({n, 32})}, 1).view({p.b, p.t, 288});
    if (p.prefill) {
      kv.key.zero_();
      kv.key.narrow(1, 0, p.t).copy_(key);
    } else {
      op::scatter_update_(kv.key, p.ix, key, 1);
    }
  }
  if (p.prefill || kv.value.defined()) {
    auto parts = (wkv.size(1) == 5120 ? wkv : gemm(lat, wkv)).view({n, 40, 128}).chunk(2, -1);
    q = at::cat({q.narrow(2, 0, 64), qr}, -1);
    T k = at::cat({parts[0], kr.expand({-1, 40, -1})}, -1);
    T v = at::constant_pad_nd(parts[1], {0, 32}, 0);
    T out = at::empty_like(q);
    if (kv.value.defined())
      atb("atb::_npu_reshape_and_cache", {k, v, kv.key, kv.value, p.slots});
    if (p.prefill)
      atb("atb::_npu_flash_attention_v3",
          {q, k, v, p.flash_mask, p.qlens, 1 / std::sqrt(96.), 40, 40, 3, out});
    else if ((plan != Standard) && p.t == 1)
      atb("atb::_npu_paged_attention",
          {q, kv.key, kv.value, 40, 40, 1 / std::sqrt(96.), p.blocks, p.lens,
           out, c10::IValue()});
    else
      atb("atb::_npu_paged_attention_splitfuse_v2",
          {q, kv.key, kv.value, p.blocks, p.lens, p.flash_mask, p.qlens, 40, 40,
           1 / std::sqrt(96.), 5, out});
    value = out.narrow(2, 0, 64).contiguous();
  } else {
    T ql = batch_mm(q.narrow(2, 0, 64).transpose(0, 1).contiguous(), wk)
               .transpose(0, 1);
    T query = at::cat({ql, qr}, -1).view({p.b, p.t * 40, 288});
    auto mask = p.mask.view({p.b, p.t, capacity});
    auto z = at::empty_like(query);
    auto view = [](const T& t) {
      TORCH_CHECK(t.scalar_type() == at::kHalf && t.is_contiguous() &&
                      t.device() == npu, "invalid SDPA input");
      return Tensor(t.data_ptr(), Tensor::Shape(t.sizes().begin(), t.sizes().end()),
                    DataType::kFloat16, Device(Device::Type::kAscend, 0));
    };
    Handle handle;
    handle.set_stream(c10_npu::getCurrentNPUStream().stream());
    Config config;
    config.set_implementation_index(1);
    ScaledDotProductAttention::Call(
        handle, config, view(query), view(kv.key), view(kv.key),
        std::optional<Tensor>{view(mask)}, 0.0, false,
        std::optional<double>{1 / std::sqrt(96.)}, false, view(z));
    z = z.view({n, 40, 288});
    value = batch_mm(z.narrow(2, 0, 256).transpose(0, 1).contiguous(), wv)
                .transpose(0, 1)
                .contiguous();
  }
  return value.view({n, 2560});
}
Cache paged_cache(int b) {
  auto alloc = [b]() {
    return op::empty_with_format({b * 3, 240, 128, 16}, at::kHalf, {}, npu, {},
                                 29);
  };
  return {alloc(), alloc()};
}
}  // namespace infini::ops::ascend310p
