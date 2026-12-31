#include "kernel.h"
#include "gpu/sequence.h"
#include <infini/ops/contracts/gated_delta_rule.h>
#include <infini/ops/contracts/gated_delta_rule_backward.h>
#include <infini/ops/contracts/grouped_gated_delta.h>
#include <infini/ops/contracts/grouped_gated_delta_backward.h>
#include <algorithm>
#include <cmath>

namespace infini::ops::aten_ops {
namespace {
using M = at::Tensor;
using I = int64_t;

M tr(const M &x) { return x.transpose(-2, -1); }

// Multiply compact Q or K [batch*heads, rows, dim] by per-value-head
// matrices [batch*heads, group, dim, width] without repeating Q or K.
M compact_left(const M &a, const M &b) {
  const auto n = a.size(0), groups = b.size(1);
  if (groups == 1) return at::bmm(a, b.squeeze(1)).unsqueeze(1);
  auto flat = b.transpose(1, 2).reshape({n, b.size(2), groups * b.size(3)});
  return at::bmm(a, flat).view({n, a.size(1), groups, b.size(3)}).transpose(1, 2);
}

// The transpose dual: each group of rows shares the same compact right
// operand. Flattening the group and row dimensions avoids a strided copy.
M compact_right(const M &a, const M &b) {
  auto rows = a.flatten(1, 2);
  return at::bmm(rows, b).view({a.size(0), a.size(1), a.size(2), b.size(2)});
}

// x strictly lower triangular => x^L=0. Invert I-x with log2(L) batched
// squarings. All chunks can be processed together, including the tail.
M unit_lower_inverse(const M &input, const M &eye) {
  auto x = input.flatten(0, 2);
#if defined(INFINIOPS_ATEN_GPU_KERNELS) && (defined(USE_MACA) || defined(INFINIOPS_ATEN_DTK))
  if (x.is_contiguous() && x.size(0) <= 65535 && x.size(2) >= 64 &&
      x.size(2) <= 160 && x.size(2) % 16 == 0) {
    auto inverse = at::empty_like(x);
    gpu::inverse_rows(x.data_ptr<float>(), inverse.data_ptr<float>(), x.size(0), x.size(2));
    return inverse.view(input.sizes());
  }
#endif
  auto y = x + eye;
  for (I k = 2; k < x.size(-1); k *= 2) {
    x = at::bmm(x, x);
    y = at::baddbmm(y, x, y);
  }
  return y.view(input.sizes());
}

struct Normalized {
  M x, inv, data;

  Normalized(M rows, double eps) : x(std::move(rows)) {
    if (eps) {
      inv = (x * x).sum(-1, true).add_(eps).rsqrt_();
      data = (x * inv).to(at::kFloat);
    } else data = x.to(at::kFloat);
  }

  M vjp(M grad) const {
    if (!inv.defined()) return grad.squeeze(2);
    // Mirror the staged BF16 graph per value head, including the rsqrt
    // derivative and both inputs of x*x, before reducing repeated heads.
    auto dy = grad.to(at::kBFloat16);
    auto xi = x.unsqueeze(2), ri = inv.unsqueeze(2);
    auto dr = (dy * xi).sum(-1, true);
    auto dx = dy * ri;
    auto extra = (dr.mul_(-0.5) * ri.pow(3)) * xi;
    dx.add_(extra).add_(extra);
    return dx.size(2) == 1 ? dx.squeeze(2) : dx.sum(2);
  }
};

struct DeltaBlocks {
  const I batch, time, heads, groups, dk, width, chunks, n;
  const double scale;
  Normalized q, k;
  M values, beta, start, end, decay, lower, weights, gram, solve;
  const bool triangular;

  M apply_system(I c, const M &rhs, bool transpose) const {
    auto matrix = transpose ? tr(solve[c]) : solve[c];
    if (triangular)
      return at::linalg_solve_triangular(matrix, rhs, transpose, true, true);
    return at::matmul(matrix, rhs);
  }

  // Keep short sequences in one solve. Bound the total score
  // workspace and retain 64-token streaming blocks for longer contexts.
  template<class A>
  static I block_width(const A &a) {
    const I t = a.q.size(1);
    if (t <= 64) return t;
    if (t > 160 || a.g.numel() * t > (2U << 20)) return 64;
    // Packet widths aligned to 16 avoid the slow odd-sized GEMM path.
    // The subgroup solver runs the full sequence without a state handoff.
#if defined(INFINIOPS_ATEN_GPU_KERNELS) && (defined(USE_MACA) || defined(INFINIOPS_ATEN_DTK))
    return (t + 15) / 16 * 16;
#else
    // Splitting many heads reduces the cubic cost of batched squaring.
    const I rows = a.g.numel() / t;
    const I span = t > 128 && rows > 32 && backend() != Device::Type::kNvidia ? (t + 1) / 2 : t;
    return (span + 15) / 16 * 16;
#endif
  }

  // Blocks are time-major. Zero beta and g on the padded tail make
  // each padded token an exact identity update of the FP32 state.
  M pack(const M &x, I group) const {
    auto y = x.transpose(1, 2);
    if (time < width * chunks) y = at::constant_pad_nd(y, {0, 0, 0, width*chunks-time});
    return y.reshape({n, group, chunks, width, x.size(-1)}).permute({2, 0, 1, 3, 4});
  }
  M unpack(const M &x) const {
    return x.permute({1, 2, 0, 3, 4}).reshape({batch, -1, chunks*width, x.size(-1)})
            .narrow(2, 0, time).transpose(1, 2);
  }

  template<class A>
  DeltaBlocks(const A &a, double eps)
      : batch(a.q.size(0)), time(a.q.size(1)), heads(a.q.size(2)), groups(a.v.size(2)/heads),
        dk(a.q.size(3)), width(block_width(a)),
        chunks((time + width - 1)/width), n(batch*heads), scale(1./std::sqrt(double(dk))),
        q(pack(view(a.q), 1).squeeze(2), eps), k(pack(view(a.k), 1).squeeze(2), eps),
        values(pack(view(a.v), groups).to(at::kFloat)),
        beta(pack(view(a.beta).unsqueeze(-1), groups)),
        triangular(backend() == Device::Type::kNvidia && width >= 64 && width <= 160) {
    auto g = pack(view(a.g).unsqueeze(-1), groups).cumsum(-2);
    if (chunks > 1) {
      start = g.exp();
      end = (g.narrow(-2, width-1, 1) - g).exp();
    }
    // Only lower entries reach exp. Above the diagonal the formal
    // differences could overflow even though they are never used.
    auto eye = at::eye(width, g.options());
    lower = at::tril(at::tril(g - tr(g), -1).exp_(), -1);
    decay = lower + eye;
    // U = beta * (V - start*K*S_in - (lower * K*K^T)*U)
    gram = at::matmul(k.data, tr(k.data)).unsqueeze(2) * lower;
    // cuBLAS can solve (I + beta * gram) U = rhs directly. The diagonal
    // is implicit, and the backward uses the transposed system.
    solve = triangular ? beta * gram : unit_lower_inverse(-beta * gram, eye);
    weights = at::matmul(q.data, tr(k.data)).unsqueeze(2) * decay;
  }

  void compute(M out, M dout = {}, M dq = {}, M dk_out = {}, M dv_out = {},
               M dg = {}, M dbeta = {}) const {
    const bool backward = dout.defined();
    auto options = values.options();
    // Undefined carries represent the known-zero initial and terminal
    // states. Single-block sequences never materialize a Dk x Dv buffer.
    M state, ds;
    // Only chunk boundaries and updates are saved for reverse. No T*Dk*Dv
    // state history and no workspace handed off between executions.
    std::vector<M> states, updates, residuals;
    M y;
    if (backward) y = pack(dout, groups).to(at::kFloat).mul(scale);
    else if (chunks > 1) y = at::empty_like(values);
    for (I c = 0; c < chunks; ++c) {
      auto kc = k.data[c], qc = q.data[c];
      auto rhs = values[c];
      if (state.defined()) rhs = rhs - start[c] * compact_left(kc, state);
      auto u = apply_system(c, beta[c] * rhs, false);
      if (backward) {
        states.push_back(state);
        updates.push_back(u);
        residuals.push_back(rhs);
      } else {
        auto output = at::matmul(weights[c], u);
        if (state.defined()) output.add_(start[c] * compact_left(qc, state));
        if (chunks == 1) {
          out.copy_(unpack(output.mul_(scale).unsqueeze(0)));
          return;
        }
        y[c].copy_(output.mul_(scale));
      }
      if (c + 1 < chunks) {
        auto next = compact_left(tr(kc), end[c] * u);
        if (state.defined()) next.add_(start[c].narrow(-2, width-1, 1) * state);
        state = next;
      }
    }
    if (!backward) {
      out.copy_(unpack(y));
      return;
    }

    // A single chunk already has the final layout. Keep its gradients
    // directly instead of allocating three copies of the full sequence.
    M dqb, dkb, dvb;
    if (chunks > 1) {
      dqb = at::empty({chunks, n, groups, width, dk}, options);
      dkb = at::empty_like(dqb);
      dvb = at::empty_like(values);
    }
    auto db = at::empty_like(beta);
    for (I c = chunks; c-- > 0;) {
      auto qc = q.data[c], kc = k.data[c], u = updates[c], s = states[c];
      auto du = at::matmul(tr(weights[c]), y[c]);
      if (ds.defined()) du.add_(end[c] * compact_left(kc, ds));
      auto rhs_grad = apply_system(c, du, true);
      auto dvc = beta[c] * rhs_grad;
      if (chunks > 1) dvb[c].copy_(dvc);
      else dvb = dvc.unsqueeze(0);
      // Recompute the unscaled residual rather than divide by beta,
      // whose legitimate value can be exactly zero.
      auto residual = residuals[c] - at::matmul(gram[c], u);
      db[c].copy_((rhs_grad * residual).sum(-1, true));
      auto dp = at::matmul(y[c], tr(u)) * decay[c];
      auto dr = at::matmul(-dvc, tr(u)) * lower[c];
      auto dqc = compact_right(dp, kc);
      auto dkc = compact_right(tr(dp), qc);
      if (s.defined()) {
        dqc.add_(start[c] * at::matmul(y[c], tr(s)));
        dkc.sub_(start[c] * at::matmul(dvc, tr(s)));
      }
      if (chunks > 1) dqb[c].copy_(dqc);
      else dqb = dqc.unsqueeze(0);
      if (ds.defined()) dkc.add_(end[c] * at::matmul(u, tr(ds)));
      dkc.add_(compact_right(dr + tr(dr), kc));
      if (chunks > 1) dkb[c].copy_(dkc);
      else dkb = dkc.unsqueeze(0);
      if (c) {
        auto next = compact_left(tr(qc), start[c] * y[c]);
        if (ds.defined()) next.add_(start[c].narrow(-2, width-1, 1) * ds);
        ds = next.sub_(compact_left(tr(kc), start[c] * dvc));
      }
    }
    // Inner-product telescoping in the zero-state recurrence gives
    // dg[t]-dg[t+1] = dot(q[t],dq[t]) - dot(v[t],dv[t]).
    auto diff = (q.data.unsqueeze(2)*dqb).sum(-1, true) - (values*dvb).sum(-1, true);
    auto gate_diff = unpack(diff).squeeze(-1);
#if defined(INFINIOPS_ATEN_MLU_STREAM)
    // MLU flip can skip the time axis when a trailing singleton head
    // retains its pre-transpose stride. Restore unit stride without a copy.
    if (gate_diff.size(2) == 1) gate_diff = gate_diff.squeeze(2).unsqueeze(2);
#endif
    auto dgate = gate_diff.flip({1}).cumsum(1).flip({1});
    dgate.narrow(1, 0, 1).zero_();
    dg.copy_(dgate);
    dbeta.copy_(unpack(db).squeeze(-1));
    dq.copy_(unpack(q.vjp(dqb).unsqueeze(2)));
    dk_out.copy_(unpack(k.vjp(dkb).unsqueeze(2)));
    dv_out.copy_(unpack(dvb));
  }
};

template<class A> Support delta_support(const A &a) {
#ifdef INFINIOPS_ATEN_EXTENSION_UNIT
  if (a.q.dtype() != DataType::kFloat32)
    return Support::No("ATen delta extension expects FP32 data");
#endif
  if (a.q.size(3) > 256 || a.v.size(3) > 256 || a.q.size(1) > 4096 || a.g.numel() > 131072)
    return Support::No("blocked delta expects widths <=256, time <=4096 and <=131072 value rows");
  return Support::Yes();
}

struct DeltaForward : Kernel<contracts::GatedDeltaRule> {
  static Support accepts(const Args &a, const Attrs &) { return delta_support(a); }
  static void run(const Args &a, const Attrs &) { DeltaBlocks(a, 0).compute(view(a.out)); }
};
struct DeltaBackward : Kernel<contracts::GatedDeltaRuleBackward> {
  static Support accepts(const Args &a, const Attrs &) { return delta_support(a); }
  static void run(const Args &a, const Attrs &) {
    DeltaBlocks(a, 0).compute({}, view(a.grad_out), view(a.dq), view(a.dk), view(a.dv), view(a.dg), view(a.dbeta));
  }
};
struct GroupedDeltaForward : Kernel<contracts::GroupedGatedDelta> {
  static Support accepts(const Args &a, const Attrs &) { return delta_support(a); }
  static void run(const Args &a, const Attrs &v) { DeltaBlocks(a, v.eps).compute(view(a.out)); }
};
struct GroupedDeltaBackward : Kernel<contracts::GroupedGatedDeltaBackward> {
  static Support accepts(const Args &a, const Attrs &) { return delta_support(a); }
  static void run(const Args &a, const Attrs &v) {
    DeltaBlocks(a, v.eps).compute({}, view(a.grad_out), view(a.dq), view(a.dk), view(a.dv), view(a.dg), view(a.dbeta));
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenDeltaGroup {
  static void publish(infini::ops::sdk::Registry &r);
};
void AtenDeltaGroup::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
#ifdef INFINIOPS_ATEN_EXTENSION_UNIT
  bind<DeltaForward, true>(r);
  bind<DeltaBackward, true>(r);
#else
  bind<DeltaForward>(r);
  bind<DeltaBackward>(r);
  bind<GroupedDeltaForward>(r);
  bind<GroupedDeltaBackward>(r);
#endif
}
INFINIOPS_IMPLEMENTATION(GROUP, AtenDeltaGroup)
