#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Flash = contracts::FlashAttnVarlenFunc;
constexpr std::size_t width = 72, heads = 16, pitch = heads * width;
constexpr float guard = -913.f;

struct Storage {
  std::vector<float> host;
  Buffer gpu;
  std::size_t offset;
  Storage(std::size_t count, std::size_t shift)
      : host(count + 8, guard), gpu(host), offset(shift) {}
  float *data() const { return static_cast<float *>(gpu.data.get()) + offset; }
  void upload(cudaStream_t stream) {
    checked(cudaMemcpyAsync(gpu.data.get(), host.data(), gpu.bytes(), cudaMemcpyHostToDevice, stream));
  }
  void unchanged() const {
    require(!std::memcmp(host.data(), gpu.read().data(), gpu.bytes()), "modified attention input");
  }
};

struct Case {
  Storage q, k, v, cq, ck, out;
  Flash::Args args;
  Case(Device device, std::size_t shift)
      : q(3 * pitch, shift), k(256 * pitch, shift), v(256 * pitch, shift),
        cq(3 * pitch, shift), ck(3 * pitch, shift), out(3 * pitch, shift),
        args{Tensor(q.data(), {3, heads, width}, DataType::kFloat32, device),
             Tensor(k.data(), {256, heads, width}, DataType::kFloat32, device),
             Tensor(v.data(), {256, heads, width}, DataType::kFloat32, device),
             Tensor(cq.data(), {4}, DataType::kInt32, device),
             Tensor(ck.data(), {4}, DataType::kInt32, device),
             Tensor(out.data(), {3, heads, width}, DataType::kFloat32, device)} {}
};

void check(const Context &first, const Context &second) {
  Case a(first.device, 4), b(first.device, 1);
  const Flash::Attrs attrs{2, 256, std::nullopt, false, {-1, -1}};
  auto plan = functional::prepare_flash_attn_varlen_func_args(first, a.args, attrs);
  std::cout << plan.provider_id() << '\n';
  for (Case *sample : {&a, &b}) {
    auto &c = *sample;
    const auto &ctx = sample == &a ? first : second;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    const auto shift = c.q.offset;
    // Same descriptors, different live prefixes. Empty KV sequences yield +0.
    const std::int32_t qa[]{0, 1, 2, 3}, qb[]{0, 2, 2, 3};
    const std::int32_t ka[]{0, 0, 256, 256}, kb[]{0, 128, 128, 256};
    const auto *qs = sample == &a ? qa : qb;
    const auto *ks = sample == &a ? ka : kb;
    std::memcpy(c.cq.host.data() + shift, qs, sizeof(qa));
    std::memcpy(c.ck.host.data() + shift, ks, sizeof(ka));
    // Equal logits make every finite mean exactly representable.
    for (std::size_t i = 0; i < 3 * pitch; ++i) c.q.host[shift + i] = float(i % 5);
    for (std::size_t i = 0; i < 256 * pitch; ++i) {
      c.k.host[shift + i] = -0.f;
      float x = float(int(i / pitch) + int(i % pitch) - 510);
      if (i == 0) x = std::numeric_limits<float>::quiet_NaN();
      if (i == 255 * pitch + 71) x = std::numeric_limits<float>::infinity();
      if (i == 129 * pitch + 72) x = -std::numeric_limits<float>::infinity();
      c.v.host[shift + i] = x;
    }
    for (auto *input : {&c.q, &c.k, &c.v, &c.cq, &c.ck}) input->upload(stream);
    for (auto *input : {&c.q, &c.k, &c.v, &c.cq, &c.ck}) {
      for (int delta : {0, 1}) {
        const Tensor bad(input->data() + delta, c.args.out.shape(), DataType::kFloat32, ctx.device);
        const Flash::Args alias{c.args.q, c.args.k, c.args.v, c.args.cu_seqlens_q,
                                c.args.cu_seqlens_k, bad};
        require(!sdk::global_registry().can_prepare<Flash>(ctx, alias, attrs), "accepted alias");
        require(!plan.run_if_supported(ctx, alias, attrs), "accepted aliased rebind");
      }
    }
    Buffer snapshot(c.out.host);
    plan.run(ctx, c.args);
    checked(cudaMemcpyAsync(snapshot.data.get(), c.out.gpu.data.get(), snapshot.bytes(),
                            cudaMemcpyDeviceToDevice, stream));
    checked(cudaStreamSynchronize(stream));
    auto expected = c.out.host;
    for (int s = 0; s < 3; ++s)
      for (int r = qs[s]; r < qs[s + 1]; ++r)
        for (std::size_t j = 0; j < pitch; ++j) {
          float sum = 0;
          for (int t = ks[s]; t < ks[s + 1]; ++t) sum += c.v.host[shift + t * pitch + j];
          const int n = ks[s + 1] - ks[s];
          expected[shift + r * pitch + j] = n ? sum / n : 0.f;
        }
    for (const auto &observed : {snapshot.read(), c.out.gpu.read()})
      for (std::size_t i = 0; i < observed.size(); ++i)
        require((std::isnan(expected[i]) && std::isnan(observed[i])) ||
                    !std::memcmp(&expected[i], &observed[i], sizeof(float)), "row or guard mismatch");
    for (auto *input : {&c.q, &c.k, &c.v, &c.cq, &c.ck}) input->unchanged();
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_varlen_d72 ORDINAL");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, ordinal)), second(first);
    first.stream = a.handle;
    second.stream = b.handle;
    check(first, second);
    std::cout << "HYGON_VARLEN_D72_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
