#ifdef INFINIOPS_ASCEND_KERNEL
namespace infini_ln_backward {
using namespace AscendC;

template<class T>
__aicore__ inline void store(GlobalTensor<T> dst, LocalTensor<float> src,
                             LocalTensor<T> raw, int n) {
  DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  if constexpr (sizeof(T) == 4) DataCopyPad(dst, src, copy);
  else {
    Cast(raw, src, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(dst, raw, copy);
  }
  PipeBarrier<PIPE_ALL>();
}

template<class T>
__aicore__ inline void stripe(GM_ADDR grad, GM_ADDR input, GM_ADDR means, GM_ADDR rstd,
    GM_ADDR weight, GM_ADDR dx, GM_ADDR dw, GM_ADDR db, GM_ADDR partial, int64_t rows, int n) {
  constexpr int width = 2048, batch = 32, group = 4;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  // Stage four contiguous rows of dy and x. Raw inputs are dead before dx
  // conversion, so share the packed transfer area with the final cast.
  pipe.InitBuffer(buf, (17 * width + 2 * batch + 16) * sizeof(float));
  auto zs = buf.Get<float>();
  auto gs = zs[group * width], w = zs[8 * width], a = zs[9 * width], b = zs[10 * width];
  auto tmp = zs[11 * width], work = zs[12 * width];
  auto raw = zs[13 * width].template ReinterpretCast<T>();
  auto m = zs[17 * width], s = m[batch], sum = s[batch], dot = sum[8];
  GlobalTensor<T> x, dy, gamma, out, vec;
  GlobalTensor<float> mu, inv, scratch;
  const bool normalize = dx || dw;
  dy.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(grad));
  if (normalize) {
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
    mu.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(means));
    inv.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rstd));
  }
  DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
  DataCopyPadExtParams<T> pad{false, 0, 0, 0};
  DataCopyPadExtParams<float> no_pad{false, 0, 0, 0};
  if (dx) {
    out.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dx));
    if (weight) {
      gamma.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(weight));
      if constexpr (sizeof(T) == 4) DataCopyPad(w, gamma, copy, pad);
      else {
        DataCopyPad(raw, gamma, copy, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(w, raw, RoundMode::CAST_NONE, n);
      }
    }
  }
  const int pitch = (n + 63) / 64 * 64;
  if (dw) Duplicate(a, 0.f, pitch);
  if (db) Duplicate(b, 0.f, pitch);
  PipeBarrier<PIPE_ALL>();
  const int64_t first = rows * GetBlockIdx() / GetBlockNum();
  const int64_t end = rows * (GetBlockIdx() + 1) / GetBlockNum();
  for (int64_t start = first; start < end; start += batch) {
    const int len = end - start < batch ? int(end - start) : batch;
    if (normalize) {
      DataCopyExtParams stats{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
      DataCopyPad(m, mu[start], stats, no_pad);
      DataCopyPad(s, inv[start], stats, no_pad);
    }
    const int step = n % 8 == 0 ? group : 1;
    for (int i = 0; i < len; i += step) {
      const int k = len - i < step ? len - i : step;
      const int64_t offset = (start + i) * n;
      DataCopyExtParams span{1, static_cast<uint32_t>(k * n * sizeof(T)), 0, 0, 0};
      if constexpr (sizeof(T) == 4) {
        DataCopyPad(gs, dy[offset], span, pad);
        if (normalize) DataCopyPad(zs, x[offset], span, pad);
      } else {
        DataCopyPad(raw, dy[offset], span, pad);
        if (normalize) DataCopyPad(raw[group * width], x[offset], span, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(gs, raw, RoundMode::CAST_NONE, k * n);
        if (normalize) Cast(zs, raw[group * width], RoundMode::CAST_NONE, k * n);
      }
      PipeBarrier<PIPE_ALL>();
      for (int j = 0; j < k; ++j) {
        auto g = gs[j * n], z = zs[j * n];
        if (db) Add(b, b, g, n);
        if (normalize) {
          Adds(z, z, -m.GetValue(i + j), n);
          PipeBarrier<PIPE_V>();
          Muls(z, z, s.GetValue(i + j), n);
          PipeBarrier<PIPE_V>();
        }
        if (dw) {
          Mul(tmp, g, z, n);
          PipeBarrier<PIPE_V>();
          Add(a, a, tmp, n);
        }
        if (dx) {
          // Parameter gradients use unweighted dy. Only dx needs dy * gamma.
          PipeBarrier<PIPE_V>();
          if (weight) {
            Mul(g, g, w, n);
            PipeBarrier<PIPE_V>();
          }
          Mul(tmp, g, z, n);
          ReduceSum(sum, g, work, n);
          PipeBarrier<PIPE_V>();
          ReduceSum(dot, tmp, work, n);
          PipeBarrier<PIPE_ALL>();
          Adds(g, g, -sum.GetValue(0) / float(n), n);
          Muls(z, z, dot.GetValue(0) / float(n), n);
          PipeBarrier<PIPE_V>();
          Sub(g, g, z, n);
          PipeBarrier<PIPE_V>();
          Muls(g, g, s.GetValue(i + j), n);
        }
        PipeBarrier<PIPE_V>();
      }
      PipeBarrier<PIPE_ALL>();
      if (dx) store(out[offset], gs, raw, k * n);
    }
  }
  if (GetBlockNum() == 1) {
    if (dw) {
      vec.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dw));
      store(vec, a, raw, n);
    }
    if (db) {
      vec.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(db));
      store(vec, b, raw, n);
    }
  } else if (dw || db) {
    // Structure of arrays, [requested parameter][block][padded column].
    scratch.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));
    const int offset = GetBlockIdx() * pitch;
    if (dw) DataCopy(scratch[offset], a, pitch);
    if (db) DataCopy(scratch[offset + (dw ? GetBlockNum() * pitch : 0)], b, pitch);
    PipeBarrier<PIPE_ALL>();
  }
}

// One strided DMA per output tile. Keep odd survivors in the lower half.
// The launch boundary orders all partial writes without a cross-core spin.
template<class T>
__aicore__ inline void finish(GM_ADDR partial, GM_ADDR dw, GM_ADDR db, int parts, int n) {
  constexpr int tile = 64;
  const int tiles = (n + tile - 1) / tile, pitch = tiles * tile;
  const int plane = GetBlockIdx() / tiles, col = GetBlockIdx() % tiles * tile;
  const int len = n - col < tile ? n - col : tile;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 49 * tile * sizeof(float));
  auto data = buf.Get<float>();
  auto raw = data[48 * tile].template ReinterpretCast<T>();
  GlobalTensor<float> src;
  GlobalTensor<T> dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partial));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(plane == 0 && dw ? dw : db));
  DataCopyExtParams copy{static_cast<uint16_t>(parts), tile * sizeof(float),
                         static_cast<uint32_t>((pitch - tile) * sizeof(float)), 0, 0};
  DataCopyPadExtParams<float> pad{false, 0, 0, 0};
  DataCopyPad(data, src[plane * parts * pitch + col], copy, pad);
  PipeBarrier<PIPE_ALL>();
  for (int left = parts; left > 1; left = (left + 1) / 2) {
    Add(data, data, data[((left + 1) / 2) * tile], (left / 2) * tile);
    PipeBarrier<PIPE_V>();
  }
  PipeBarrier<PIPE_ALL>();
  store(dst[col], data, raw, len);
}
} // namespace infini_ln_backward

extern "C" __global__ __aicore__ void infini_ln_backward_rows(
    GM_ADDR dy, GM_ADDR x, GM_ADDR m, GM_ADDR s, GM_ADDR w, GM_ADDR dx,
    GM_ADDR dw, GM_ADDR db, GM_ADDR partial, int64_t count, int n, int dtype) {
  using namespace infini_ln_backward;
  if (dtype == 0) stripe<float>(dy, x, m, s, w, dx, dw, db, partial, count, n);
  else if (dtype == 1) stripe<half>(dy, x, m, s, w, dx, dw, db, partial, count, n);
  else stripe<bfloat16_t>(dy, x, m, s, w, dx, dw, db, partial, count, n);
}

extern "C" __global__ __aicore__ void infini_ln_backward_finish(
    GM_ADDR partial, GM_ADDR dw, GM_ADDR db, int parts, int n, int dtype) {
  using namespace infini_ln_backward;
  if (dtype == 0) finish<float>(partial, dw, db, parts, n);
  else if (dtype == 1) finish<half>(partial, dw, db, parts, n);
  else finish<bfloat16_t>(partial, dw, db, parts, n);
}
#else
#include "../layer_norm_rows.h"
#include <infini/ops/contracts/layer_norm_backward.h>
#include "aclrtlaunch_infini_ln_backward_rows.h"
#include "aclrtlaunch_infini_ln_backward_finish.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
using Base = ascend::layer_norm_rows::RowPlan<contracts::LayerNormBackward>;
struct Rows final : Base {
  struct Split {
    int parts, tiles;
    explicit Split(const Args &a) {
      const auto count = a.mean.numel();
      parts = count <= 8 ? 1 : count < 48 ? static_cast<int>(count) : 48;
      tiles = parts == 1 ? 0 : ((a.input.size(-1) + 63) / 64) *
          (int(bool(a.grad_weight)) + int(bool(a.grad_bias)));
    }
    // Context allocators promise capacity, not alignment. Reserve room
    // to align the device-side FP32 partials inside the caller's lease.
    std::size_t bytes() const { return tiles ? parts * tiles * 64 * sizeof(float) + 31 : 0; }
  };
  const Split split;

  static Support supports(const Context &c, const Args &a, const Attrs &) {
    if (auto ok = ascend::layer_norm_rows::supported(c, a.input); !ok) return ok;
    const auto bytes = Split(a).bytes();
    if (!bytes) return Support::Yes();
    if (!c.workspace && !c.workspace_size_in_bytes) {
      // FP32 ACLNN needs no scratch. Never sample a multi-block
      // replacement on a call with no way to provide its partials.
      if (a.input.dtype() == DataType::kFloat32 && !c.acquire_workspace)
        return Support::No("FP32 LayerNorm partials require a workspace or allocator");
      return Support::Yes();
    }
    const auto base = reinterpret_cast<std::uintptr_t>(c.workspace);
    if (!base || c.workspace_size_in_bytes < bytes || base > UINTPTR_MAX - bytes)
      return Support::No("invalid LayerNorm partial buffer");
    bool disjoint = true;
    Contract::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
      const auto p = reinterpret_cast<std::uintptr_t>(t.data());
      const auto span = t.numel() * t.element_size();
      if (p && (p > UINTPTR_MAX - span || (base < p + span && p < base + bytes)))
        disjoint = false;
    });
    return disjoint ? Support::Yes() : Support::No("LayerNorm partial buffer overlaps a tensor");
  }

  Rows(const Context &ctx, const Args &a, const Attrs &) : Base(ctx), split(a) {}
  std::size_t workspace_size_in_bytes() const override { return split.bytes(); }
  void execute(const Context &c, const Args &a, const Attrs &) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    const auto parts = split.parts, tiles = split.tiles;
    const auto base = reinterpret_cast<std::uintptr_t>(c.workspace);
    void *partial = tiles ? reinterpret_cast<void *>((base + 31) & ~std::uintptr_t(31)) : nullptr;
    auto stream = static_cast<aclrtStream>(c.stream);
    auto dw = a.grad_weight ? ptr(*a.grad_weight) : nullptr;
    auto db = a.grad_bias ? ptr(*a.grad_bias) : nullptr;
    check(aclrtlaunch_infini_ln_backward_rows(parts, stream, ptr(a.grad_out), ptr(a.input),
        ptr(a.mean), ptr(a.rstd), a.weight ? ptr(*a.weight) : nullptr,
        a.grad_input ? ptr(*a.grad_input) : nullptr, dw, db, partial,
        a.mean.numel(), a.input.size(-1), type(a.input)));
    if (tiles)
      check(aclrtlaunch_infini_ln_backward_finish(tiles, stream, partial, dw, db,
          parts, a.input.size(-1), type(a.input)));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(CANDIDATE, Rows)
