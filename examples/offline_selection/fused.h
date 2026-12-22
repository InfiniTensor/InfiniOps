#pragma once
#include "experiment.h"
#include <infini/ops/contracts/fused_add_rms_norm.h>

namespace sample {
struct Fused {
  using Op = contracts::FusedAddRmsNorm;
  size_t rows, width;
  Buffer<> x, residual, weight, scratch;
  std::vector<float> expected_x, expected_residual;
  size_t computed = 0;

  Fused(Context &ctx, size_t m, size_t n) : rows(m), width(n),
      x(ctx,m*n), residual(ctx,m*n), weight(ctx,n), scratch(ctx,m*n) {
    for (size_t i=0; i<m*n; ++i) {
      x.host[i] = .5f * std::cos(i*.03);
      residual.host[i] = .4f * std::sin(i*.15);
    }
    for (size_t j=0; j<n; ++j)
      weight.host[j] = 1.f + .01f * std::sin(j*.01);
    weight.upload();
    ctx.workspace = scratch.ptr + 64;
    ctx.workspace_size_in_bytes = m*n*sizeof(float);
  }
  std::string label() const { return std::to_string(rows)+"x"+std::to_string(width); }
  Op::Args args() const {
    return {x.view({rows,width}), residual.view({rows,width}), weight.view({width})};
  }
  Op::Attrs attrs() const { return {1e-5f}; }
  void reset() { x.upload(); residual.upload(); }
  void verify(size_t steps) {
    if (computed != steps) {
      expected_x = x.host;
      expected_residual = residual.host;
      for (size_t t=0; t<steps; ++t)
        for (size_t i=0; i<expected_x.size(); i+=width) {
          double sum = 0;
          for (size_t j=0; j<width; ++j) {
            const float v = (expected_residual[i+j] += expected_x[i+j]);
            sum += double(v)*v;
          }
          double f = 1./std::sqrt(sum/width + attrs().epsilon);
          for (size_t j=0; j<width; ++j)
            expected_x[i+j] = expected_residual[i+j]*f*weight.host[j];
        }
      computed = steps;
    }
    x.expect(expected_x, 2e-6, 2e-5);
    residual.expect(expected_residual, 2e-6, 2e-5);
    weight.expect(weight.host);
  }
  template<class F> void audit(F run) {
    reset();
    for (size_t step=1; step<=4; ++step) {
      run();
      verify(step);
    }
  }
  // The product rejects rank one. A caller may explicitly provide a
  // decomposition, but only before submitting anything.
  void fallback(Worker &w, const std::string &deployment) {
    auto &ctx = w.ctx;
    const auto &reg = sdk::global_registry();
    require(rows == 1, "rank-one check requires one row");
    Op::Args a{x.view({width}), residual.view({width}), weight.view({width})};
    auto scope = MeasurementProfile{Lifetime::Retained,Objective::Latency,1,1}
        .scope(w.target(), deployment, ExecutionMode::Eager, ctx.workspace_size_in_bytes);
    SelectionSession s(reg, scope, drain);
    require(!s.probe<Op>(ctx,a,attrs()).eligible, "unexpected default support");
    Policy recipe;
    for (const auto &id : reg.provider_ids<Op>(ctx.device.type()))
      if (reg.is_composed<Op>(id,ctx.device.type())) recipe.provider_id = id;
    auto plan = s.prepare<Op>(ctx,a,attrs(),{},recipe);
    require(plan.provider_id()==recipe.provider_id, "fallback not selected");
    reset();
    auto short_ctx = ctx;
    --short_ctx.workspace_size_in_bytes;
    bool rejected = false;
    try { plan.call(short_ctx, a); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "short scratch accepted");
    x.expect(x.host);
    residual.expect(residual.host);
    plan.call(ctx, a);
    check(cudaStreamSynchronize(stream(ctx)));
    verify(1);
    std::cout << "rank-one fallback and undersized workspace verified\n";
  }
};
} // namespace sample
