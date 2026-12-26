#include "kernel.h"
#ifdef INFINIOPS_HYGON_REPLACE_BACKWARD
#include "dtk/replace.h"
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
#include <torch_npu/csrc/core/npu/NPUStream.h>
extern "C" void launch_npu_patch_layout(void *, unsigned char *, unsigned char *,
                                        unsigned, unsigned, unsigned);
extern "C" void launch_npu_pool(void *stream, unsigned char *x, unsigned char *w,
    unsigned char *y, unsigned char *pooled, unsigned char *inverse,
    unsigned rows, unsigned channels, unsigned width, float eps);
extern "C" void launch_npu_split(void *stream, unsigned char *ids, unsigned char *pos,
    unsigned char *table, unsigned char *image, unsigned char *dy,
    unsigned rows, unsigned width, unsigned count, float scale, int64_t padding);
extern "C" void launch_npu_replace(void *stream, unsigned char *ids, unsigned char *pos,
    unsigned char *table, unsigned char *image, unsigned char *out,
    unsigned rows, unsigned width, unsigned count, float scale);
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/vision.h"
#include "gpu/patch.h"
#ifdef INFINIOPS_ATEN_BANG
#include "gpu/norms.h"
#endif
#endif
#include <infini/ops/contracts/patch_projection.h>
#include <infini/ops/contracts/patch_projection_backward.h>
#include <infini/ops/contracts/patch_merge_norm.h>
#include <infini/ops/contracts/patch_merge_norm_backward.h>
#include <infini/ops/contracts/embedding_replace.h>
#include <infini/ops/contracts/embedding_replace_backward.h>
#include <infini/ops/contracts/pool_rms_norm.h>
#include <infini/ops/contracts/pool_rms_norm_backward.h>

namespace infini::ops::aten_ops {
namespace {
using T = at::Tensor;
constexpr auto fp32 = at::kFloat;
template<class C>
struct Vision : Kernel<C> {
  static Support accepts(const typename C::Args &, const typename C::Attrs &) { return Support::Yes(); }
};

#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
bool paired_image(const T &x, const T &w) {
#ifdef INFINIOPS_ATEN_BANG
  // Large images favor the vendor's full transposition kernel.
  if (x.numel() > 1024 * 3 * 14 * 14) return false;
#endif
  return x.dim() == 4 && x.size(0) == 1 && x.size(1) == 3 &&
         w.size(2) == 14 && w.size(3) == 14 &&
         x.is_contiguous() && x.numel() <= INT32_MAX &&
         reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(unsigned) == 0;
}

void project_layout(const T &x, T &packed, const T &dp = {}, const T &dx = {},
                    const T &dy = {}, const Tensor *dbias = nullptr) {
  gpu::project_layout(x.data_ptr(), packed.data_ptr(), dp.defined() ? dp.data_ptr() : nullptr,
                      dx.defined() ? dx.data_ptr() : nullptr, x.size(3), x.numel(),
                      dy.defined() ? dy.data_ptr() : nullptr,
                      dbias ? const_cast<void *>(dbias->data()) : nullptr, dy.defined() ? dy.size(1) : 0);
#ifdef INFINIOPS_ATEN_BANG
  if (dbias) view(*dbias).copy_(dy.sum(0, false, fp32));
#endif
}
#endif

#ifdef INFINIOPS_ATEN_ASCENDC
bool npu_patch_grid(const T &x, const T &w) {
  return x.dim() == 4 && x.size(0) == 1 && x.size(1) == 3 &&
         w.size(2) == 14 && w.size(3) == 14 && x.size(3) % 112 == 0 &&
         x.is_contiguous() && x.numel() <= INT32_MAX && x.numel() >= 588 * 128 &&
         reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0;
}

void npu_change_layout(const T &image, const T &rows, bool reverse) {
  auto a = static_cast<unsigned char *>(image.data_ptr());
  auto b = static_cast<unsigned char *>(rows.data_ptr());
  launch_npu_patch_layout(c10_npu::getCurrentNPUStream().stream(), reverse ? b : a, reverse ? a : b,
                          image.size(3), rows.size(0), reverse);
}
#endif

// Each pixel occurs exactly once. No padding, overlap or scatter-add.
T patches(const T &x, const T &w) {
  if (x.dim() == 2) return x;
  const auto channels = x.size(1), h = w.size(2), k = w.size(3);
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
  if (paired_image(x, w)) {
    auto out = at::empty({x.numel() / (channels*h*k), channels*h*k}, x.options());
    project_layout(x, out);
    return out;
  }
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
  if (npu_patch_grid(x, w)) {
    auto out = at::empty({x.numel() / (channels*h*k), channels*h*k}, x.options());
    npu_change_layout(x, out, false);
    return out;
  }
#endif
  return x.reshape({x.size(0), channels, x.size(2)/h, h, x.size(3)/k, k})
      .permute({0, 2, 4, 1, 3, 5}).reshape({-1, channels*h*k});
}

struct Project : Vision<contracts::PatchProjection> {
  static void run(const Args &a, const Attrs &) {
    auto w = view(a.w), x = patches(view(a.x), w), y = view(a.y);
    if (a.bias) at::addmm_out(y, view(*a.bias), x, w.flatten(1).t());
    else at::mm_out(y, x, w.flatten(1).t());
  }
};

#ifdef INFINIOPS_ATEN_DTK
// DTK BF16 NN GEMM has produced incorrect pixel gradients with a
// power-of-two reduction and an unaligned feature row. Use NT for
// that combination. Transposing every unaligned matrix also slowed
// small and irregular reductions. Reuse the disjoint weight-gradient
// output as scratch until its own GEMM is launched.
T pixel_grad(const T &dy, const T &w, const T &scratch = {}) {
  auto flat = w.flatten(1);
  constexpr int64_t vector_bytes = 16;
  const auto reduction = flat.size(0);
  const bool power_of_two = (reduction & (reduction - 1)) == 0;
  if (power_of_two && flat.size(1) % (vector_bytes / sizeof(at::BFloat16)) != 0) {
    auto transposed = scratch.defined() ? scratch.view({flat.size(1), flat.size(0)})
                                        : at::empty({flat.size(1), flat.size(0)}, flat.options());
    transposed.copy_(flat.t());
    return at::mm(dy, transposed.t());
  }
  return at::mm(dy, flat);
}
#endif

struct ProjectGrad : Vision<contracts::PatchProjectionBackward> {
  static void run(const Args &a, const Attrs &) {
    auto dy = view(a.dy), w = view(a.w);
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.dx && a.dw && a.dw->IsContiguous() && dy.is_contiguous() && dy.numel() <= INT32_MAX &&
        (!a.dbias || (a.dbias->IsContiguous() && dy.size(1) % 16 == 0)) && a.x.ndim() == 4) {
      const auto x = view(a.x), dx = view(*a.dx);
      if (paired_image(x, w) && paired_image(dx, w)) {
        // The layout kernel reads each packed gradient before replacing
        // that same element with the activation for the weight GEMM.
#ifdef INFINIOPS_ATEN_DTK
        auto rows = pixel_grad(dy, w, view(*a.dw));
#else
        auto rows = at::mm(dy, w.flatten(1));
#endif
        project_layout(x, rows, rows, dx, dy, a.dbias ? &*a.dbias : nullptr);
        auto flat = view(*a.dw).view({dy.size(1), -1});
        at::mm_out(flat, dy.t(), rows);
        return;
      }
    }
#endif
    if (a.dx) {
      auto dx = view(*a.dx);
      if (dx.dim() == 2) at::mm_out(dx, dy, w.flatten(1));
      else {
        const auto h = w.size(2), k = w.size(3);
#ifdef INFINIOPS_ATEN_DTK
        auto dp = pixel_grad(dy, w);
#else
        auto dp = at::mm(dy, w.flatten(1));
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
        if (npu_patch_grid(dx, w)) npu_change_layout(dx, dp, true);
        else
#endif
        // Split destination axes instead of materializing and copying a
        // second image. Dimension splitting also works for padded rows.
        dx.view({dx.size(0), dx.size(1), dx.size(2)/h, h, dx.size(3)/k, k})
            .copy_(dp.view({dx.size(0), dx.size(2)/h, dx.size(3)/k, dx.size(1), h, k})
                      .permute({0, 3, 1, 4, 2, 5}));
      }
    }
    if (a.dw) {
      auto dw = view(*a.dw), rows = patches(view(a.x), w);
      if (dw.is_contiguous()) {
        auto flat = dw.view({dw.size(0), -1});
        at::mm_out(flat, dy.t(), rows);
      } else {
        dw.copy_(at::mm(dy.t(), rows).view_as(w));
      }
    }
    if (a.dbias) {
      auto db = view(*a.dbias);
#ifdef INFINIOPS_ATEN_ASCENDC
      at::sum_out(db, dy, at::IntArrayRef{0}, false);
#else
      db.copy_(dy.sum(0, false, fp32));
#endif
    }
  }
};

template<class V>
T rearrange(const T &x, const V &v, bool inverse) {
  const auto h = v.grid[0]/2, w = v.grid[1]/2;
  const auto rows = inverse ? 4*h*w : h*w;
  if (v.order) return x.reshape({rows, -1});
  if (inverse) return x.reshape({h, w, 2, 2, -1}).transpose(1, 2).reshape({rows, -1});
  return x.reshape({h, 2, w, 2, -1}).transpose(1, 2).reshape({rows, -1});
}

#ifdef INFINIOPS_ATEN_GPU_KERNELS
template<bool Pool, bool Backward, class A, class V>
bool fused_patch(const A &a, const V &v) {
  auto raw = [](const Tensor &t) { return static_cast<unsigned short *>(const_cast<void *>(t.data())); };
  auto stats = [](const Tensor &t) { return static_cast<float *>(const_cast<void *>(t.data())); };
  auto optional = [&](const auto &t) { return t ? raw(*t) : nullptr; };
  auto width = a.w.numel();
  if (!a.w.IsContiguous() || width % 16 || width > (Pool ? 1280 : 5120)) return false;
  gpu::PatchRows args{};
  args.width = width;
  args.weight = raw(a.w);
  args.grid_width = v.grid[1];
  args.eps = v.eps;
  if constexpr (Backward) {
    if (!a.dy.IsContiguous() || !a.dx.IsContiguous() || (a.dw && !a.dw->IsContiguous()) ||
        a.dx.numel() > INT32_MAX) return false;
    args.dy = raw(a.dy);
    args.out = raw(a.dx);
    args.dw = optional(a.dw);
  } else {
    if (!a.y.IsContiguous() || !a.x.IsContiguous() || a.x.numel() > INT32_MAX) return false;
    args.out = raw(a.y);
    args.x = raw(a.x);
  }
  if constexpr (Pool) {
    if (!a.r.IsContiguous()) return false;
    if (!a.pooled.IsContiguous()) {
      // Transposed saved activations are common after NCHW pooling.
      if (!Backward || a.pooled.stride(0) != 1 || a.pooled.stride(1) != a.pooled.size(0))
        return false;
      args.pooled_transposed = true;
    }
    args.pooled = raw(a.pooled);
    if constexpr (Backward) args.x = args.pooled;
    args.inverse = stats(a.r);
    args.rows = a.r.numel();
    gpu::pool_norm(args);
  } else {
    if (!a.mean.IsContiguous() || !a.rstd.IsContiguous() || !a.x.IsContiguous()) return false;
    args.packed = v.order;
    args.pre = v.norm;
    args.x = raw(a.x);
    args.mean = stats(a.mean);
    args.inverse = stats(a.rstd);
    args.rows = a.mean.numel();
    if constexpr (Backward) {
      if (a.dbias && !a.dbias->IsContiguous()) return false;
      args.dbias = optional(a.dbias);
    } else {
      if (!a.bias.IsContiguous()) return false;
      args.bias = raw(a.bias);
    }
    gpu::merge_norm(args);
  }
  return true;
}
#endif

struct Merge : Vision<contracts::PatchMergeNorm> {
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    if (fused_patch<false, false>(a, v)) return;
#endif
    auto x = view(a.x);
    if (!v.norm) x = rearrange(x, v, false);
    auto [y, m, r] = at::native_layer_norm(x.to(fp32), {x.size(1)},
                                           view(a.w).to(fp32), view(a.bias).to(fp32), v.eps);
    view(a.y).copy_(v.norm ? rearrange(y.to(at::kBFloat16), v, false) : y);
    view(a.mean).copy_(m.flatten());
    view(a.rstd).copy_(r.flatten());
  }
};

struct MergeGrad : Vision<contracts::PatchMergeNormBackward> {
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    if (fused_patch<false, true>(a, v)) return;
#endif
    auto x = view(a.x), dy = view(a.dy);
    if (v.norm) dy = rearrange(dy, v, true);
    else x = rearrange(x, v, false);
    auto w = view(a.w).to(fp32);
    // The bias value does not enter the derivative. Its descriptor tells
    // the native kernel which shape and dtype to use for dbias.
    auto [dx, dw, db] = at::native_layer_norm_backward(
        dy.to(fp32), x.to(fp32), {x.size(1)}, view(a.mean).unsqueeze(1),
        view(a.rstd).unsqueeze(1), w, w, {true, bool(a.dw), bool(a.dbias)});
    if (a.dw) view(*a.dw).copy_(dw);
    if (a.dbias) view(*a.dbias).copy_(db);
    view(a.dx).copy_(v.norm ? dx : rearrange(dx.to(at::kBFloat16), v, true));
  }
};

struct Replace : Vision<contracts::EmbeddingReplace> {
  static void run(const Args &a, const Attrs &v) {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG) || defined(INFINIOPS_ATEN_ASCENDC)
    if (a.ids.IsContiguous() && a.table.IsContiguous() && a.pos.IsContiguous() &&
        a.updates.IsContiguous() && a.y.IsContiguous() && a.y.numel() <= INT32_MAX &&
#ifndef INFINIOPS_ATEN_GPU_KERNELS
        a.pos.numel() <= 2048 && a.pos.numel() % 8 == 0 &&
        a.y.size(1) <= 8192 && a.y.size(1) % 128 == 0 &&
#endif
        a.y.size(0) <= 65535 && a.y.size(1) <= 65536) {
#ifdef INFINIOPS_ATEN_ASCENDC
      auto addr = [](const Tensor &t) { return static_cast<unsigned char *>(const_cast<void *>(t.data())); };
      launch_npu_replace(c10_npu::getCurrentNPUStream().stream(), addr(a.ids), addr(a.pos),
                         addr(a.table), addr(a.updates), addr(a.y), a.y.size(0), a.y.size(1),
                         a.pos.numel(), v.scale);
#else
      gpu::embed(static_cast<const int64_t *>(a.ids.data()), a.table.data(), a.updates.data(),
                 static_cast<const int *>(a.pos.data()), const_cast<void *>(a.y.data()),
                 a.y.size(0), a.y.size(1), a.pos.numel(), v.scale);
#endif
      return;
    }
#endif
    auto pos = view(a.pos).to(at::kLong);
    auto ids = view(a.ids).clone().index_fill_(0, pos, 0);
    auto y = view(a.y);
    if (v.scale == 1) at::index_select_out(y, view(a.table), 0, ids);
    else y.copy_(view(a.table).index_select(0, ids).to(fp32).mul_(v.scale));
    y.index_copy_(0, pos, view(a.updates));
  }
};

struct ReplaceGrad : Vision<contracts::EmbeddingReplaceBackward> {
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_HYGON_REPLACE_BACKWARD
    // Recheck addresses on every execution, including prepared-plan rebinds.
    auto packed = [](const Tensor &t) {
      return t.IsContiguous() && !(reinterpret_cast<uintptr_t>(t.data()) & 15u);
    };
    // Near-saturated masks have little duplicate work to amortize.
    // All-image inputs instead need only a packed gather after clearing.
    const auto rows = a.dy.size(0), images = a.pos.numel();
    if (a.dy.size(1) == 4096 && rows <= (a.dtable ? 512u : 65535u) &&
        (a.dtable ? images == rows || images * 8 <= rows * 7 : rows > 512 || images >= 8) &&
        packed(a.dy) && a.ids.IsContiguous() && a.pos.IsContiguous() &&
        (!a.dtable || packed(*a.dtable)) && (!a.dupdates || packed(*a.dupdates))) {
      if (a.dtable) view(*a.dtable).zero_();
      dtk::replace_backward(static_cast<const int64_t *>(a.ids.data()),
                            static_cast<const int *>(a.pos.data()), a.pos.numel(), a.dy.data(),
                            a.dtable ? const_cast<void *>(a.dtable->data()) : nullptr,
                            a.dupdates ? const_cast<void *>(a.dupdates->data()) : nullptr,
                            a.dy.size(0), v.padding_idx, v.scale);
      return;
    }
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG) || defined(INFINIOPS_ATEN_ASCENDC)
    if (a.dy.IsContiguous() && a.ids.IsContiguous() && a.pos.IsContiguous() &&
        (!a.dupdates || a.dupdates->IsContiguous()) && (!a.dtable || a.dtable->IsContiguous()) &&
#ifndef INFINIOPS_ATEN_GPU_KERNELS
        a.dupdates && a.dtable && a.pos.numel() % 8 == 0 &&
        a.dy.size(1) <= 8192 && a.dy.size(1) % 128 == 0 &&
#endif
        a.dy.size(0) <= 512 && a.dy.size(1) <= 65536) {
      if (a.dtable) view(*a.dtable).zero_();
#ifdef INFINIOPS_ATEN_ASCENDC
      auto addr = [](const Tensor &t) { return static_cast<unsigned char *>(const_cast<void *>(t.data())); };
      launch_npu_split(c10_npu::getCurrentNPUStream().stream(), addr(a.ids), addr(a.pos),
                       addr(*a.dtable), addr(*a.dupdates), addr(a.dy), a.dy.size(0), a.dy.size(1),
                       a.pos.numel(), v.scale, v.padding_idx);
#else
      gpu::split_embeddings(static_cast<const int64_t *>(a.ids.data()), static_cast<const int *>(a.pos.data()),
                            a.pos.numel(), a.dy.data(),
                            a.dtable ? const_cast<void *>(a.dtable->data()) : nullptr,
                            a.dupdates ? const_cast<void *>(a.dupdates->data()) : nullptr,
                            a.dy.size(0), a.dy.size(1), v.padding_idx, v.scale);
#endif
      return;
    }
#endif
    auto pos = view(a.pos).to(at::kLong), dy = view(a.dy);
    if (a.dupdates) {
      auto di = view(*a.dupdates);
      at::index_select_out(di, dy, 0, pos);
    }
    if (!a.dtable) return;
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    if (a.dy.IsContiguous() && a.dtable->IsContiguous() && dy.size(0) <= 2048 &&
        dy.size(1) <= 65536) {
      auto ids = view(a.ids).clone().index_fill_(0, pos, -1);
      auto [keys, order] = ids.sort();
      auto table = view(*a.dtable);
      table.zero_();
      gpu::replace_gradient(keys.data_ptr<int64_t>(), order.data_ptr<int64_t>(), dy.data_ptr(),
                            table.data_ptr(), dy.size(0), dy.size(1), v.padding_idx, v.scale);
      return;
    }
#endif
    auto ids = view(a.ids).clone().index_fill_(0, pos, 0);
    auto g = dy.to(fp32).index_fill_(0, pos, 0);
    if (v.padding_idx >= 0) g.masked_fill_(ids.eq(v.padding_idx).unsqueeze(1), 0);
    // Accumulate only touched IDs in FP32. Avoid a second full-size FP32 table.
    if (backend() == Device::Type::kNvidia || backend() == Device::Type::kHygon ||
        backend() == Device::Type::kMetax || backend() == Device::Type::kCambricon) {
      // A fixed T-row scratch buffer permits graph capture. Only the first
      // occurrence of each ID contributes a nonzero rounded gradient.
      auto [keys, order] = ids.sort();
      auto first = at::ones_like(keys, keys.options().dtype(at::kBool));
      first.slice(0, 1).copy_(keys.slice(0, 1).ne(keys.slice(0, 0, -1)));
      auto group = first.cumsum(0, at::kLong).sub_(1);
      auto sum = at::zeros_like(g);
      sum.index_add_(0, group, g.index_select(0, order));
      if (v.scale != 1) sum.mul_(v.scale);
#ifdef INFINIOPS_HYGON_REPLACE_BACKWARD
      // Preserve sort, FP32 index_add and scaling. The old final index_add
      // adds one BF16 value and otherwise only positive zeros to each row.
      if (dy.size(0) > 2048 && dy.size(0) <= 65535 && dy.size(1) == 4096 &&
          packed(a.dy) && packed(*a.dtable) && a.ids.IsContiguous()) {
        auto rounded = sum.to(at::kBFloat16).add_(0.);
        auto table = view(*a.dtable);
        table.zero_();
        dtk::scatter_groups(keys.data_ptr<int64_t>(), group.data_ptr<int64_t>(),
                            rounded.data_ptr(), table.data_ptr(), dy.size(0));
        return;
      }
#endif
      auto rows = sum.index_select(0, group).masked_fill_(first.logical_not().unsqueeze(1), 0);
      view(*a.dtable).zero_().index_add_(0, keys, rows.to(at::kBFloat16));
      return;
    }
    auto [keys, inv, counts] = at::_unique2(ids, true, true, false);
    auto sum = at::zeros({keys.numel(), g.size(1)}, g.options());
    sum.index_add_(0, inv, g);
    if (v.scale != 1) sum.mul_(v.scale);
    view(*a.dtable).zero_().index_copy_(0, keys, sum.to(at::kBFloat16));
  }
};

struct Pool : Vision<contracts::PoolRmsNorm> {
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    if (fused_patch<true, false>(a, v)) return;
#endif
#if defined(INFINIOPS_ATEN_BANG) || defined(INFINIOPS_ATEN_ASCENDC)
    if (a.x.IsContiguous() && a.w.IsContiguous() && a.y.IsContiguous() && a.r.IsContiguous() &&
        a.pooled.IsContiguous() && a.w.numel() % 128 == 0 && a.w.numel() <= 1280 &&
        a.x.numel() <= INT32_MAX && v.grid[1] * a.w.numel() <= 65535 * 16) {
#ifdef INFINIOPS_ATEN_BANG
      gpu::PatchRows args{};
      args.width = a.w.numel();
      args.rows = a.r.numel();
      args.grid_width = v.grid[1];
      args.eps = v.eps;
      args.x = static_cast<const unsigned short *>(a.x.data());
      args.weight = static_cast<const unsigned short *>(a.w.data());
      args.pooled = static_cast<unsigned short *>(const_cast<void *>(a.pooled.data()));
      args.out = static_cast<unsigned short *>(const_cast<void *>(a.y.data()));
      args.inverse = static_cast<float *>(const_cast<void *>(a.r.data()));
      gpu::pool_norm(args);
#else
      auto addr = [](const Tensor &t) { return static_cast<unsigned char *>(const_cast<void *>(t.data())); };
      launch_npu_pool(c10_npu::getCurrentNPUStream().stream(), addr(a.x), addr(a.w),
                      addr(a.y), addr(a.pooled), addr(a.r), a.r.numel(), a.w.numel(), v.grid[1], v.eps);
#endif
      return;
    }
#endif
    auto x = view(a.x), p = view(a.pooled);
    auto grid = x.reshape({v.grid[0]/4, 4, v.grid[1]/4, 4, -1});
    p.copy_(grid.mean({1, 3}, false, fp32).reshape_as(p));
    auto u = p.to(fp32), r = view(a.r);
    at::mean_out(r, u.square(), {1}, false);
    r.add_(v.eps).rsqrt_();
    view(a.y).copy_(u.mul_(r.unsqueeze(1)).mul_(view(a.w).to(fp32).add_(1)));
  }
};

struct PoolGrad : Vision<contracts::PoolRmsNormBackward> {
  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    if (fused_patch<true, true>(a, v)) return;
#endif
#ifdef INFINIOPS_ATEN_BANG
    if (a.dx.IsContiguous() && a.w.IsContiguous() && a.dy.IsContiguous() && a.r.IsContiguous() &&
        (!a.dw || a.dw->IsContiguous()) && a.w.numel() % 128 == 0 && a.w.numel() <= 1280 &&
        a.dx.numel() <= INT32_MAX && a.r.numel() >= 64 && a.r.numel() <= 4096) {
      auto x = view(a.pooled).contiguous();
      auto grad = at::empty_like(x);
      auto partial = a.dw ? at::empty({64, x.size(1)}, x.options().dtype(fp32)) : T();
      auto raw = [](const Tensor &t) { return static_cast<unsigned short *>(const_cast<void *>(t.data())); };
      gpu::RmsRows ctx{int(x.size(0)), int(x.size(1)), int(x.size(1)), true, v.eps,
                       static_cast<const unsigned short *>(x.data_ptr()), raw(a.w),
                       static_cast<float *>(const_cast<void *>(a.r.data())),
                       static_cast<unsigned short *>(grad.data_ptr()), raw(a.dy),
                       a.dw ? raw(*a.dw) : nullptr};
      gpu::rms(ctx, a.dw ? partial.data_ptr<float>() : nullptr);
      gpu::PatchRows args{};
      args.width = ctx.width;
      args.rows = ctx.rows;
      args.grid_width = v.grid[1];
      args.out = raw(a.dx);
      args.dy = ctx.out;
      gpu::pool_norm(args);
      return;
    }
#endif
    auto g = view(a.dy).to(fp32), r = view(a.r).unsqueeze(1);
    auto u = view(a.pooled).to(fp32).mul_(r);
    if (a.dw) view(*a.dw).copy_((g*u).sum(0));
    g.mul_(view(a.w).to(fp32).add_(1));
    g.addcmul_(u, (g*u).mean(1, true), -1).mul_(r);
    auto dx = view(a.dx);
    dx.view({v.grid[0]/4, 4, v.grid[1]/4, 4, -1})
        .copy_(g.to(at::kBFloat16).mul_(0.0625).view({v.grid[0]/4, 1, v.grid[1]/4, 1, -1}));
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenVisionGroup {
  static void publish(infini::ops::sdk::Registry &r);
};
void AtenVisionGroup::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<Project>(r);
  bind<ProjectGrad>(r);
  bind<Merge>(r);
  bind<MergeGrad>(r);
  bind<Replace>(r);
  bind<ReplaceGrad>(r);
  bind<Pool>(r);
  bind<PoolGrad>(r);
}
INFINIOPS_IMPLEMENTATION(GROUP, AtenVisionGroup)
