#include "session.h"
#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/contracts/softmax.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using Values = std::vector<float>;
using Clock = std::chrono::steady_clock;
using baseline::Session;
constexpr int warmups = 10, batches = 21, repeats = 50;
int checked = 0, failures = 0;
bool native_only = false;

struct Buffer {
  std::shared_ptr<void> memory;
  Tensor tensor;
  Buffer(Session &s, const Values &data, std::vector<std::size_t> shape)
      : memory(s.allocate(data.size() * sizeof(float))),
        tensor(memory.get(), shape, DataType::kFloat32, s.device()) {
    s.upload(memory.get(), data.data(), data.size() * sizeof(float));
  }
};

template<class C>
void sample(Session &s, const std::string &key, const typename C::Args &args,
            const typename C::Attrs &attrs, Buffer &output, const Values &gold) {
  auto &reg = sdk::global_registry();
  auto ctx = s.context();
  auto ids = reg.provider_ids<C>(s.device().type());
  std::sort(ids.begin(), ids.end());
  if (ids.empty()) std::cout << key << "\t-\tmissing\n";
  for (const auto &id : ids) {
    if (native_only && id.rfind("portable.host.", 0) == 0) continue;
    Policy policy{id};
    auto support = reg.can_prepare<C>(ctx, args, attrs, policy);
    if (!support) {
      std::cout << key << '\t' << id << "\tunsupported\t" << support.reason << '\n';
      continue;
    }
    auto plan = reg.prepare<C>(ctx, args, attrs, policy);
    if (plan.provider_id() != id) throw std::runtime_error("provider mismatch");
    ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
    auto ws = s.allocate(ctx.workspace_size_in_bytes);
    ctx.workspace = ctx.workspace_size_in_bytes ? ws.get() : nullptr;
    Values result(gold.size(), std::numeric_limits<float>::quiet_NaN());
    s.upload(output.memory.get(), result.data(), result.size() * sizeof(float));
    auto verify = [&]() {
      s.download(result.data(), output.memory.get(), result.size() * sizeof(float));
      double error = 0;
      for (std::size_t i = 0; i < gold.size(); ++i) {
        double delta = std::abs(double(result[i]) - gold[i]);
        if (!std::isfinite(delta) || delta > 2e-6 + 2e-5 * std::abs(gold[i])) {
          std::cerr << key << ' ' << id << " mismatch at " << i << " actual "
                    << result[i] << " expected " << gold[i] << '\n';
          return -1.0;
        }
        error = std::max(delta, error);
      }
      return error;
    };
    auto run = [&](int n) {
      for (int i = 0; i < n; ++i) plan.run(ctx, args);
      s.synchronize();
    };
    run(1);
    if (verify() < 0) { ++failures; continue; }
    run(warmups);
    std::vector<double> times;
    for (int i = 0; i < batches; ++i) {
      auto start = Clock::now();
      run(repeats);
      times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats);
    }
    auto error = verify();
    if (error < 0) { ++failures; continue; }
    auto sorted = times;
    std::sort(sorted.begin(), sorted.end());
    std::cout << key << '\t' << id << "\tpass\t" << error << '\t'
              << sorted[batches / 2] << '\t' << sorted[(95 * batches - 1) / 100];
    for (double t : times) std::cout << '\t' << t;
    std::cout << std::endl;
    ++checked;
  }
}

void exercise(Session &s, std::size_t m, std::size_t n) {
  const std::string shape = "\t" + std::to_string(m) + "x" + std::to_string(n);
  Values a(m*n), b(m*n), w(n), ref(m*n);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = (int((i * 17 + i / 37) % 31) - 15) / 16.f;
    b[i] = (int((i * 13 + i / 53) % 29) - 14) / 16.f;
  }
  std::copy_n(b.begin(), n, w.begin());
  Buffer x(s,a,{m,n}), y(s,b,{m,n}), weight(s,w,{n}), out(s,ref,{m,n});
  auto binary = [&](auto fn) {
    for (std::size_t i = 0; i < a.size(); ++i) ref[i] = fn(i);
  };
  binary([&](auto i) { return a[i] + b[i]; });
  sample<contracts::Add>(s,"add"+shape,{x.tensor,y.tensor,out.tensor},{},out,ref);
  binary([&](auto i) { return a[i] - 0.5f*w[i%n]; });
  sample<contracts::Add>(s,"add_broadcast"+shape,{x.tensor,weight.tensor,out.tensor},{-0.5},out,ref);
  binary([&](auto i) { return a[i]*b[i]; });
  sample<contracts::Mul>(s,"mul"+shape,{x.tensor,y.tensor,out.tensor},{},out,ref);
  for (std::size_t i = 0; i < a.size(); i += n) {
    double sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += a[i+j]*a[i+j];
    for (std::size_t j = 0; j < n; ++j) ref[i+j] = a[i+j]*w[j]/std::sqrt(sum/n+1e-6);
  }
  sample<contracts::RmsNorm>(s,"rms_norm"+shape,{x.tensor,weight.tensor,out.tensor},{1e-6f},out,ref);
  for (std::size_t i = 0; i < a.size(); i += n) {
    double sum = 0;
    for (std::size_t j = 0; j < n; ++j) sum += std::exp(double(a[i+j]));
    for (std::size_t j = 0; j < n; ++j) ref[i+j] = std::exp(double(a[i+j]))/sum;
  }
  sample<contracts::Softmax>(s,"softmax"+shape,{x.tensor,out.tensor},{-1},out,ref);
  if (m == n) {
    std::fill(ref.begin(), ref.end(), 0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t k = 0; k < n; ++k)
        for (std::size_t j = 0; j < n; ++j) ref[i*n+j] += a[i*n+k]*b[k*n+j];
    sample<contracts::Gemm>(s,"gemm"+shape,{x.tensor,y.tensor,out.tensor},{},out,ref);
  }
}
} // namespace

int main(int argc, char **argv) try {
  native_only = argc == 3 && std::string(argv[2]) == "--native-only";
  if (argc != 2 && !native_only) throw std::runtime_error("usage: measure DEVICE_INDEX [--native-only]");
  auto session = baseline::open_session(std::stoi(argv[1]));
  exercise(*session, 7, 129);
  exercise(*session, 128, 128);
  exercise(*session, 512, 512);
  session->finish();
  return failures || !checked ? 1 : 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 2;
}
