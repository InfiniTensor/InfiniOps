#include "rms_norm_key.h"
#include "fused_add_rms_norm_key.h"
#include "recurrent_gated_delta_rule_key.h"
#include "experiment.h"
#include "fused.h"
#include "state.h"
#include <infini/ops/contracts/rms_norm.h>

namespace sample {
struct Rms {
  using Op = contracts::RmsNorm;
  size_t rows, width;
  Buffer<> x, weight, out;
  std::vector<float> ref;
  Rms(const Context &ctx, size_t m, size_t n) : rows(m), width(n),
      x(ctx,m*n), weight(ctx,n), out(ctx,m*n), ref(m*n) {
    for (size_t j=0; j<n; ++j) weight.host[j] = 1.f + .25f * std::sin(j);
    for (size_t i=0; i<m*n; ++i) x.host[i] = std::cos(i*.031);
    reference();
    x.upload();
    weight.upload();
  }
  std::string label() const { return std::to_string(rows)+"x"+std::to_string(width); }
  Op::Args args() const {
    return {x.view({rows,width}), weight.view({width}), out.view({rows,width})};
  }
  Op::Attrs attrs() const { return {1e-5f}; }
  void reference() {
    for (size_t i=0; i<x.host.size(); i+=width) {
      double sum = 0;
      for (size_t j=0; j<width; ++j) sum += double(x.host[i+j])*x.host[i+j];
      const auto f = 1./std::sqrt(sum/width + attrs().eps);
      for (size_t j=0; j<width; ++j) ref[i+j] = x.host[i+j]*f*weight.host[j];
    }
  }
  void reset() { out.upload(); }
  void verify(size_t) { out.expect(ref, 2e-6, 2e-5); }
  template<class F> void audit(F run) {
    for (float value : {-.5f, 1.f}) {
      x.host[0] = value;
      x.upload();
      reference();
      reset();
      run();
      verify(1);
      x.expect(x.host);
      weight.expect(weight.host);
    }
  }
};
size_t count(const char *s) {
  size_t end;
  auto n = std::stoull(s,&end);
  require(s[end]=='\0' && n && n<=1048576, "invalid count");
  return n;
}
} // namespace sample

int main(int argc, char **argv) try {
  using namespace sample;
  require(argc == 7 || argc == 8, "selection audit|bench SDK_DIGEST WORKLOAD ROWS WIDTH CALLS [--seeds]");
  Suggestions seeds;
  if (argc == 8) {
    require(std::string(argv[7]) == "--seeds", "unknown option");
    std::string key, id;
    while (std::cin >> std::setw(65537) >> key) {
      require(bool(std::cin >> std::setw(257) >> id) && seeds.size() < 4096 && key.size() <= 65536 &&
              id.size() <= 256 && seeds.emplace(key, id).second, "invalid trial suggestions");
    }
  }
  bool audit = std::string(argv[1]) == "audit";
  require(audit || std::string(argv[1])=="bench", "invalid mode");
  Worker worker;
  auto target = worker.target();
  std::cout << argv[1] << ' ' << argv[2] << ' ' << target.physical_id << ' '
            << target.runtime << ' ' << target.architecture << std::endl;
  const auto rows = count(argv[4]), width = count(argv[5]), calls = count(argv[6]);
  require(rows*width <= (1u<<26), "oversized fixture");
  const std::string fixture = argv[3];
  auto run = [&](auto &data) {
    for (auto life : {Lifetime::PerCall, Lifetime::Retained, Lifetime::HotGraph})
      experiment(worker, data, life, calls, argv[2], audit, seeds);
  };
  if (fixture == "rms") {
    Rms data(worker.ctx, rows, width);
    run(data);
  } else if (fixture == "fused") {
    Fused data(worker.ctx, rows, width);
    run(data);
    if (audit && rows == 1) data.fallback(worker, argv[2]);
  } else if (fixture == "state") {
    require((rows+1)*width*width <= (1u<<24), "oversized state");
    State data(worker.ctx, rows, width);
    run(data);
  } else {
    throw std::invalid_argument("unknown fixture");
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
