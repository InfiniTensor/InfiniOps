#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/fused_add_rms_norm.h>

#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Args = contracts::FusedAddRmsNorm::Args;
using Bits = std::vector<std::uint16_t>;
constexpr auto bf = DataType::kBFloat16;
constexpr auto reuse = "ascend.aclnn.fused_add_rms_norm.context_workspace.v1";

void verify(Device device, std::size_t width, const Policy &policy) {
  Stream stream, other;
  Context ctx(device);
  ctx.stream = stream.value;
  // Half-ULP ties above and below 1 round to 1. Normalizing the FP32
  // intermediate would instead split this row into two different outputs.
  Bits x(width + 32, 0x42aa), r = x, w = x, expected = x, sum = x;
  auto view = [&](const auto &buffer, std::size_t offset, bool weight = false) {
    auto base = buffer.view(device, {x.size()}, bf);
    auto ptr = static_cast<const std::uint16_t *>(base.data()) + offset;
    return Tensor(const_cast<std::uint16_t *>(ptr),
                  weight ? Tensor::Shape{width} : Tensor::Shape{1, width}, bf, device);
  };
  Buffer<std::uint16_t> first(stream.value, x), skip(stream.value, x), gamma(stream.value, x);
  const Args initial{view(first, 16), view(skip, 16), view(gamma, 16, true)};
  auto plan = functional::prepare_fused_add_rms_norm_args(ctx, initial, {0.f}, policy);
  const auto id = policy.provider_id.empty()
      ? std::string("pilot.ascend.fused_add_rms_norm.0:") + contracts::FusedAddRmsNorm::hash
      : policy.provider_id;
  require(plan.provider_id() == id, "unexpected fused RMS provider");
  const auto bytes = plan.workspace_size_in_bytes();
  Buffer<std::uint16_t> scratch(stream.value, Bits((bytes + 1) / 2 + 16));
  if (bytes) {
    ctx.workspace = const_cast<void *>(scratch.view(device, {bytes / 2}, bf).data());
    ctx.workspace_size_in_bytes = bytes;
  }
  for (std::size_t offset : {16u, 1u, 16u}) {
    for (std::size_t i = 0; i < width; ++i) {
      const auto j = offset + i;
      x[j] = sum[j] = 0x3f80;
      r[j] = i % 4 ? 0x3b80 : 0xbb00; // +2^-8 or -2^-9
      w[j] = expected[j] = (j % 2) ? 0xbf80 : 0x4000;
    }
    Buffer<std::uint16_t> a(stream.value, x), b(stream.value, r), c(stream.value, w);
    const Args args{view(a, offset), view(b, offset), view(c, offset, true)};
    auto reject = [&](const Context &context, const Args &bad) {
      try {
        plan.run(context, bad);
      } catch (const std::invalid_argument &) {
        return;
      }
      throw std::runtime_error("invalid fused RMS binding accepted");
    };
    Context foreign = ctx;
    foreign.stream = other.value;
    reject(foreign, args);
    reject(ctx, {args.input, args.input, args.weight});
    reject(ctx, {args.input, view(a, offset + 1), args.weight});
    reject(ctx, {args.input, args.residual, view(b, offset, true)});
    reject(ctx, {args.input, args.residual, std::nullopt});
    if (bytes) {
      auto bad = ctx;
      bad.workspace_size_in_bytes = bytes - 1;
      reject(bad, args);
      bad = ctx;
      bad.workspace = const_cast<void *>(args.input.data());
      reject(bad, args);
    }
    a.compare(x);
    b.compare(r);
    c.compare(w);
    plan.run(ctx, args);
    a.compare(expected);
    b.compare(sum);
    c.compare(w);
    for (auto *v : {&x, &r, &w, &expected, &sum})
      v->assign(width + 32, 0x42aa);
  }
  first.compare(x);
  skip.compare(x);
  gamma.compare(x);
  std::cout << "PASS width=" << width << " provider=" << id << " workspace=" << bytes << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected logical device ordinal and default or workspace");
    const std::string mode = argv[2];
    require(mode == "default" || mode == "workspace", "invalid provider selection");
    // Run separately: a failed repeatable query retires this provider for the process.
    const Policy policy = mode == "workspace" ? Policy{reuse} : Policy{};
    const auto device = select_device(std::stoi(argv[1]));
    for (auto width : {2560u, 5120u})
      verify(device, width, policy);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
