#include "device.h"
#include <infini/ops/contracts/copy.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <unistd.h>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Copy = contracts::Copy;
using Word = std::uint16_t;
const Policy pitched{"cambricon_bang.cambricon.movement.copy.pitched"};
const std::string baseline = std::string("pilot.cambricon.copy.0:") + Copy::hash;
constexpr auto bf = DataType::kBFloat16;

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (unsigned i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  if (auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID"))
    require(std::strcmp(uuid, expected) == 0, "wrong MLU UUID");
  std::cout << "PID " << getpid() << " logical0=" << prop.name << " uuid=" << uuid << std::endl;
}

void exercise(Context &ctx, Queue &first, Queue &second, std::size_t rows,
              std::size_t width, std::size_t pitch, bool accepted) {
  const auto &r = sdk::global_registry();
  const Tensor::Shape shape{rows, width};
  const auto stride = static_cast<std::ptrdiff_t>(pitch);
  const auto cols = static_cast<std::ptrdiff_t>(width);
  std::vector<Word> input(rows * pitch + 64), clear(rows * width + 64, 0xa5a5);
  Buffer x(input.size() * 2), y(clear.size() * 2);
  auto bind = [&](Buffer &src, Buffer &dst, int in, int out) {
    return Copy::Args{Tensor(static_cast<Word *>(src.data) + in, shape, bf, ctx.device, {stride, 1}),
                      Tensor(static_cast<Word *>(dst.data) + out, shape, bf, ctx.device)};
  };
  ctx.stream = first.value;
  const auto original = bind(x, y, 0, 0);
  const Copy::Attrs attrs{width % 2 == 0};
  require(r.can_replace<Copy>(ctx, original, attrs, pitched) == accepted, "eligibility");
  require(bool(r.can_prepare<Copy>(ctx, original, attrs, pitched)) == accepted, "policy");
  for (auto use : {sdk::Use::Immediate, sdk::Use::Retained, sdk::Use::Cached})
    require(r.prepare_for<Copy>(ctx, original, attrs, use).provider_id() == baseline,
            "candidate changed ordinary plan selection");
  auto plan = r.prepare_for<Copy>(ctx, original, attrs, sdk::Use::Cached,
                                  accepted ? pitched : Policy{});
  require(plan.provider_id() == (accepted ? pitched.provider_id : baseline), "plan ID");
  if (accepted) require(!plan.workspace_size_in_bytes(), "unexpected scratch");
  Buffer scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  Tensor overlap(static_cast<Word *>(x.data) + 1, shape, bf, ctx.device);
  require(!plan.run_if_supported(ctx, {original.input, overlap}, attrs), "overlap accepted");
  require(!plan.run_if_supported(ctx, original, {!attrs.non_blocking}), "attribute mismatch");
  if (accepted) {
    Context no_stream(ctx.device);
    require(!plan.run_if_supported(no_stream, original, attrs), "missing stream");
    Tensor changed(x.data, shape, bf, ctx.device, {stride - 1, 1});
    require(!plan.run_if_supported(ctx, {changed, original.out}, attrs), "stride mismatch");
    Tensor padded(y.data, shape, bf, ctx.device, {cols + 1, 1});
    require(!r.can_prepare<Copy>(ctx, {original.input, padded}, attrs, pitched), "padded output");
    require(!r.can_prepare<Copy>(ctx, {original.input, original.input}, attrs, pitched), "alias");
    Tensor broadcast(x.data, {1, width}, bf, ctx.device);
    require(!r.can_prepare<Copy>(ctx, {broadcast, original.out}, attrs, pitched), "broadcast");
    Tensor half(x.data, shape, DataType::kFloat16, ctx.device, {stride, 1});
    Tensor out(y.data, shape, DataType::kFloat16, ctx.device);
    require(!r.can_prepare<Copy>(ctx, {half, out}, attrs, pitched), "wrong dtype");
  }
  for (int turn = 0; turn < 2; ++turn) {
    Buffer next_x(x.bytes), next_y(y.bytes);
    auto &src = turn ? next_x : x;
    auto &dst = turn ? next_y : y;
    ctx.stream = turn ? second.value : first.value;
    const int in = turn * 3, out = turn * 5;
    const auto args = bind(src, dst, in, out);
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = Word((i + turn * 17) * 40503u);
    constexpr Word special[]{0, 0x8000, 1, 0x807f, 0x7f80, 0xff80, 0x7fc5, 0xff81};
    std::copy_n(special, 8, input.data() + in);
    auto expected = clear;
    for (std::size_t i = 0; i < rows; ++i)
      std::copy_n(input.data() + in + i * pitch, width, expected.data() + out + i * width);
    src.put(input);
    dst.put(clear);
    plan.run(ctx, args, attrs);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(dst.get<Word>() == expected && src.get<Word>() == input, "data or guards changed");
  }
  ctx.workspace = nullptr;
  ctx.workspace_size_in_bytes = 0;
  std::cout << "PASS " << rows << "x" << width << " pitch=" << pitch << " " << plan.provider_id()
            << std::endl;
}
} // namespace

int main() try {
  identify();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue a, b;
  Context ctx(Device(Device::Type::kCambricon, 0));
  for (std::size_t w : {15, 16, 17, 128, 512, 1024, 1025, 65535, 65536, 75264, 131071,
                        131072, 131073, 260003, 524287, 524288, 524289})
    exercise(ctx, a, b, 8, w, w + 37, (w >= 16 && w <= 1024) || (w >= 65536 && w <= 524288));
  exercise(ctx, a, b, 3, 128, 129, false);
  exercise(ctx, a, b, 4, 127, 128, true);
  exercise(ctx, a, b, 12, 16, 200003, true);
  exercise(ctx, a, b, 32, 17, 1011, true);
  exercise(ctx, a, b, 33, 17, 1011, false);
  exercise(ctx, a, b, 2, 65537, 65538, true);
  exercise(ctx, a, b, 7, 131137, 131138, true);
  exercise(ctx, a, b, 32, 131073, 131075, true);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
