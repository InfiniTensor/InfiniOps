#pragma once
#include "experiment.h"
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>
#include <numeric>

namespace sample {
// One key head, two value heads. The last pool slot is a canary.
struct State {
  using Op = contracts::RecurrentGatedDeltaRule;
  size_t batch, d;
  Buffer<> q,k,v,g,beta,pool,out;
  Buffer<int> slots;
  std::vector<float> expected_pool, expected_out;
  size_t computed = 0;

  State(const Context &c, size_t b, size_t width) : batch(b), d(width),
      q(c,b*d), k(c,b*d), v(c,b*2*d), g(c,b*2), beta(c,b*2),
      pool(c,(b+1)*2*d*d), out(c,b*2*d), slots(c,b) {
    for (size_t i=0; i<b*d; ++i) {
      q.host[i] = std::cos(i*.11);
      k.host[i] = std::sin(i*.07);
    }
    for (size_t i=0; i<v.host.size(); ++i) v.host[i] = .4f*std::cos(i*.17);
    for (size_t i=0; i<pool.host.size(); ++i) pool.host[i] = .03f*std::sin(i*.019);
    std::fill(out.host.begin(), out.host.end(), -23.f);
    std::fill(g.host.begin(), g.host.end(), -.02f);
    std::fill(beta.host.begin(), beta.host.end(), .4f);
    q.upload(); k.upload(); v.upload(); g.upload(); beta.upload();
    std::iota(slots.host.begin(), slots.host.end(), 0);
    slots.upload();
  }
  std::string label() const { return std::to_string(batch)+"x2x"+std::to_string(d); }
  Op::Args args() const {
    return {q.view({batch,1,1,d}), k.view({batch,1,1,d}), v.view({batch,1,2,d}),
            g.view({batch,1,2}), beta.view({batch,1,2}), pool.view({batch+1,2,d,d}),
            slots.view({batch}), slots.view({batch}), out.view({batch,1,2,d}), std::nullopt};
  }
  Op::Attrs attrs() const { return {true}; }
  void reset() { pool.upload(); out.upload(); }
  void step() {
    for (size_t b=0; b<batch; ++b) {
      int slot = slots.host[b];
      if (slot < 0 || size_t(slot)>batch) continue;
      const float *q0 = q.host.data()+b*d, *k0 = k.host.data()+b*d;
      const double qs = 1./std::sqrt(std::inner_product(q0,q0+d,q0,1e-6));
      const double ks = 1./std::sqrt(std::inner_product(k0,k0+d,k0,1e-6));
      for (size_t h=0; h<2; ++h) {
        const size_t gate = b*2+h;
        const double decay = std::exp(double(g.host[gate]));
        for (size_t row=0; row<d; ++row) {
          float *s = expected_pool.data()+((slot*2+h)*d+row)*d;
          const size_t i = gate*d+row;
          double dot = 0.;
          for (size_t j=0; j<d; ++j) dot += s[j]*decay*k0[j]*ks;
          double correction = (v.host[i]-dot)*beta.host[gate];
          double y = 0.;
          for (size_t j=0; j<d; ++j) {
            s[j] = s[j]*decay + correction*k0[j]*ks;
            y += s[j]*q0[j]*qs;
          }
          expected_out[i] = y/std::sqrt(double(d));
        }
      }
    }
  }
  void compare() {
    pool.expect(expected_pool, 2e-6, 2e-5);
    out.expect(expected_out, 2e-6, 2e-5);
    slots.expect(slots.host);
    for (auto *input : {&q, &k, &v, &g, &beta}) input->expect(input->host);
  }
  void verify(size_t steps) {
    if (computed != steps) {
      expected_pool = pool.host;
      expected_out = out.host;
      for (size_t t=0; t<steps; ++t) step();
      computed = steps;
    }
    compare();
  }
  template<class F> void audit(F run) {
    reset();
    computed = 0;
    expected_pool = pool.host;
    expected_out = out.host;
    for (int t=0; t<5; ++t) {
      std::iota(slots.host.begin(),slots.host.end(),0);
      if (t==1) std::reverse(slots.host.begin(), slots.host.end());
      if (t==2) slots.host[0] = -1;
      if (t==3) slots.host[0] = int(batch+1);
      v.host[0] = t==4 ? .4f : .05f*t;
      slots.upload();
      v.upload();
      step();
      run();
      compare();
    }
  }
};
} // namespace sample
