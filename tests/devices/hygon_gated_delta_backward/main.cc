#include <infini/ops/contracts/gated_delta_rule_backward.h>
#include "../cuda_eager_fixture.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Backward = contracts::GatedDeltaRuleBackward;
using BF16 = infini::rt::BFloat16;
using Size = std::size_t;

struct Storage {
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  Size bytes;

  explicit Storage(Size n) : bytes(n) {
    void *p = nullptr;
    checked(cudaMalloc(&p, n));
    data.reset(p);
  }

  void upload(const void *p) {
    checked(cudaMemcpy(data.get(), p, bytes, cudaMemcpyHostToDevice));
  }

  void record(std::ofstream &file) const {
    std::vector<char> host(bytes);
    checked(cudaMemcpy(host.data(), data.get(), bytes, cudaMemcpyDeviceToHost));
    file.write(host.data(), bytes);
  }
};

void exercise(Context ctx, Size length, Size heads, Size key, bool extreme,
              std::ofstream &file) {
  constexpr Size value = 128;
  const Size rows = length * heads;
  Storage q(rows * key * 2), k(q.bytes), v(rows * value * 2), dy(v.bytes);
  Storage g(rows * 4), beta(g.bytes);
  Storage dq(q.bytes), dk(k.bytes), dv(v.bytes), dg(g.bytes), dbeta(beta.bytes);

  std::mt19937 rng(143 + length);
  for (auto *buf : {&q, &k, &v, &dy}) {
    std::vector<BF16> data(buf->bytes / sizeof(BF16));
    for (auto &x : data) {
      const float scale = buf == &q || buf == &k ? 0.125f : 1.f;
      x = BF16::FromFloat((int(rng() % 2049) - 1024) * scale / 1024.f);
    }
    buf->upload(data.data());
  }
  std::vector<float> decay(rows), weight(rows);
  for (Size i = 0; i < rows; ++i) {
    decay[i] = extreme ? (i % 5 ? -0.f : -1000.f) : -float(rng() % 1024) / 4096.f;
    weight[i] = extreme ? float(i % 2) : float(rng() % 1024) / 1024.f;
  }
  g.upload(decay.data());
  beta.upload(weight.data());

  auto matrix = [&](Storage &buf, Size cols) {
    return Tensor(buf.data.get(), {1, length, heads, cols}, DataType::kBFloat16, ctx.device);
  };
  auto gate = [&](Storage &buf) {
    return Tensor(buf.data.get(), {1, length, heads}, DataType::kFloat32, ctx.device);
  };
  Backward::Args args{matrix(q, key), matrix(k, key), matrix(v, value), gate(g), gate(beta),
                      matrix(dy, value), matrix(dq, key), matrix(dk, key), matrix(dv, value),
                      gate(dg), gate(dbeta)};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Backward>(ctx, args, {});
  require(plan.provider_id() == "hygon.dtk.gated_delta_rule_backward", "unexpected provider");
  const Size bytes = plan.workspace_size_in_bytes();
  require(bytes > 0 && !plan.capture_safe(), "unexpected backward policy");
  Storage workspace(bytes + 512);
  ctx.workspace = static_cast<char *>(workspace.data.get()) + 256;
  ctx.workspace_size_in_bytes = bytes - 1;
  bool rejected = false;
  try {
    plan.run(ctx, args);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "accepted a short workspace");
  ctx.workspace_size_in_bytes = bytes;
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  checked(cudaMemsetAsync(workspace.data.get(), 0xa5, workspace.bytes, stream));
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(stream));
  for (Size offset : {Size(0), bytes + 256}) {
    std::vector<unsigned char> guard(256);
    checked(cudaMemcpy(guard.data(), static_cast<char *>(workspace.data.get()) + offset,
                       guard.size(), cudaMemcpyDeviceToHost));
    for (auto x : guard) require(x == 0xa5, "workspace guard changed");
  }
  for (auto *buf : {&dq, &dk, &dv, &dg, &dbeta}) buf->record(file);
  std::cout << plan.provider_id() << " length=" << length << " heads=" << heads
            << " key=" << key << " extreme=" << extreme << " workspace=" << bytes << '\n';
}
} // namespace

// Run the same binary against the two installed DTK SDKs and compare the raw
// files with cmp. Each case writes dq, dk, dv, dg, dbeta in contract order.
int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: hygon_gated_delta_backward ORDINAL OUTPUT");
    const int index = std::stoi(argv[1]);
    checked(cudaSetDevice(index));
    Stream stream;
    Context ctx(Device(Device::Type::kHygon, index));
    ctx.stream = stream.handle;
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(argv[2], std::ios::binary);
    for (auto t : {95, 96, 106, 115, 117, 121, 122, 141, 155, 168, 296, 306, 320, 321})
      exercise(ctx, t, 48, 128, false, file);
    exercise(ctx, 117, 48, 128, true, file);
    exercise(ctx, 141, 48, 64, false, file);
    exercise(ctx, 1, 1, 128, false, file);
    file.close();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
