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

  std::vector<char> read() const {
    std::vector<char> host(bytes);
    checked(cudaMemcpy(host.data(), data.get(), bytes, cudaMemcpyDeviceToHost));
    return host;
  }

  void record(std::ofstream &file) const {
    file.write(read().data(), bytes);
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
  if (key == 64 && length <= 128) {
    // Reuse the prepared metadata on a second, ordered stream. Check live
    // bindings even when only the address (not the shape or stride) changes.
    Stream other;
    ctx.stream = other.handle;
    auto reject = [&](const Backward::Args &bad) {
      try {
        plan.run(ctx, bad);
      } catch (const std::invalid_argument &) {
        return;
      }
      throw std::runtime_error("accepted invalid backward binding");
    };
    auto shifted = [&](Storage &buffer, Size offset, Size cols) {
      return Tensor(static_cast<char *>(buffer.data.get()) + offset,
                    {1, length, heads, cols}, DataType::kBFloat16, ctx.device);
    };
    auto invalid = [&](Tensor key_in, Tensor dy_in, Tensor dk_out, Tensor dv_out) {
      reject({args.q, key_in, args.v, args.g, args.beta, dy_in, args.dq,
              dk_out, dv_out, args.dg, args.dbeta});
    };
    invalid(args.k, args.grad_out, args.dk, args.v);
    invalid(args.k, args.grad_out, args.dq, args.dv);
    invalid(args.k, shifted(dv, 2, value), args.dk, args.dv);
    invalid(shifted(k, 1, key), args.grad_out, args.dk, args.dv);
    invalid(args.k, args.grad_out, shifted(workspace, 256, key), args.dv);

    // Keep element alignment but break vector alignment on both reads and
    // writes. The original inputs and all five gradients must stay intact.
    Storage new_k(k.bytes + 4), new_dv(dv.bytes + 4);
    Storage new_dq(dq.bytes), new_dk(dk.bytes), new_dg(dg.bytes), new_dbeta(dbeta.bytes);
    const auto key_data = k.read();
    checked(cudaMemcpy(static_cast<char *>(new_k.data.get()) + 2, key_data.data(),
                       k.bytes, cudaMemcpyHostToDevice));
    checked(cudaMemsetAsync(new_dv.data.get(), 0x35, new_dv.bytes, other.handle));
    Backward::Args rebound{args.q, shifted(new_k, 2, key), args.v, args.g, args.beta,
                           args.grad_out, matrix(new_dq, key), matrix(new_dk, key),
                           shifted(new_dv, 2, value), gate(new_dg), gate(new_dbeta)};
    plan.run(ctx, rebound);
    checked(cudaStreamSynchronize(other.handle));
    const auto result = new_dv.read();
    require(result[0] == 0x35 && result[1] == 0x35 && result[dv.bytes + 2] == 0x35 &&
            result[dv.bytes + 3] == 0x35, "shifted dv guard changed");
    require(std::vector<char>(result.begin() + 2, result.end() - 2) == dv.read() &&
            new_dq.read() == dq.read() && new_dk.read() == dk.read() &&
            new_dg.read() == dg.read() && new_dbeta.read() == dbeta.read(),
            "rebound gradients differ");
    const auto input = new_k.read();
    require(std::vector<char>(input.begin() + 2, input.end() - 2) == key_data,
            "rebound key changed");
  }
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
    for (auto t : {16, 17, 63, 64, 65, 106, 117, 127, 128})
      exercise(ctx, t, 48, 64, false, file);
    exercise(ctx, 115, 48, 64, true, file);
    file.close();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
