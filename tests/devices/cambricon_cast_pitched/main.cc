#include "device.h"
#include <infini/ops/contracts/cast.h>

#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Cast = contracts::Cast;
using BF = std::uint16_t;
using FP = std::uint32_t;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
const Device card(Device::Type::kCambricon, 0);
const Policy pitched{"cambricon_bang.cambricon.conversion.cast.pitched"};

void identify() {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "set approved PCI address");
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", static_cast<unsigned char>(prop.uuid.uuid[i]));
  const auto expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "device UUID mismatch");
  std::cout << "visible=1 device=" << prop.name << " uuid=" << uuid << std::endl;
}

void verify(std::size_t rows, std::size_t left, std::size_t right, std::size_t blocks) {
  const auto cols = blocks / 2 * (left + right), count = rows * cols;
  Buffer x((count + 16) * 2), y((count + 16) * 4), z((count + 16) * 2);
  Queue first, other;
  Context ctx(card);
  ctx.stream = first.value;
  ctx.acquire_workspace = [](std::size_t) -> WorkspaceLease { throw std::bad_alloc(); };
  auto &registry = sdk::global_registry();
  auto bind = [&](std::size_t col, std::size_t width, int offset) -> Cast::Args {
    return {Tensor(static_cast<BF *>(x.data) + rows * col + offset, {rows * width}, bf, card),
            Tensor(static_cast<FP *>(y.data) + col + 3 * offset, {rows, width}, fp,
                   card, {std::ptrdiff_t(cols), 1})};
  };

  for (auto use : {sdk::Use::Immediate, sdk::Use::Retained, sdk::Use::Cached}) {
    for (const Policy &policy : {Policy{}, pitched}) {
      std::vector<sdk::Plan<Cast>> plans;
      for (auto w : {left, right}) {
        auto a = bind(0, w, 0);
        plans.push_back(registry.prepare_for<Cast>(ctx, a, {}, use, policy));
        auto &plan = plans.back();
        require(!plan.workspace_size_in_bytes(), "nonzero workspace");
        require(plan.provider_id() == (policy.provider_id.empty()
                    ? "cambricon_bang.cambricon.conversion.cast.strided" : pitched.provider_id),
                "wrong provider");
        for (int off : {0, 1}) {
          Cast::Args alias{a.input, Tensor(static_cast<FP *>(x.data) + off, {rows, w}, fp,
                                           card, {std::ptrdiff_t(cols), 1})};
          require(!registry.can_prepare<Cast>(ctx, alias, {}, policy), "accepted alias");
          require(!plan.run_if_supported(ctx, alias, {}), "accepted alias on rebind");
        }
      }
      for (int offset : {0, 1}) {
        ctx.stream = offset ? other.value : first.value;
        std::vector<BF> input(count + 16, 0x55aa), restored(count + 16, 0x1234);
        std::vector<FP> expected(count + 16, 0xabcdef01);
        auto poison = expected;
        auto initial = restored;
        std::size_t col = 0;
        for (std::size_t i = 0; i < blocks; ++i) {
          const auto width = i % 2 ? right : left;
          for (std::size_t j = 0; j < rows * width; ++j) {
            // Cover every BF16 word, with a distinct pattern in each block.
            const BF word = BF(j * 49157 + i * 97 + offset * 13);
            const auto index = j / width * cols + col + j % width;
            input[rows * col + j + offset] = word;
            expected[index + 3 * offset] = FP(word) << 16;
            // The dense CNNL consumer canonicalizes NaNs on narrowing.
            restored[index + 1] = (word & 0x7fff) > 0x7f80 ? 0x7f81 : word;
            initial[index + 1] = BF(~restored[index + 1]);
          }
          col += width;
        }
        x.put(input);
        y.put(poison);
        z.put(initial);
        col = 0;
        for (std::size_t i = 0; i < blocks; ++i) {
          const auto width = i % 2 ? right : left;
          plans[i % 2].call(ctx, bind(col, width, offset));
          col += width;
        }
        // Consume the complete output in stream order before synchronization.
        functional::cast(ctx, Tensor(static_cast<FP *>(y.data) + 3 * offset, {rows, cols}, fp, card),
                         Tensor(static_cast<BF *>(z.data) + 1, {count}, bf, card));
        check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
        require(x.get<BF>() == input && y.get<FP>() == expected && z.get<BF>() == restored,
                "input, packed output, consumer or guard mismatch");
      }
    }
  }
  std::cout << "PASS " << rows << " rows, " << blocks << " blocks, " << cols << " columns\n";
}

// Use logical indices for the reference so a gap between outer planes
// cannot be mistaken for a constant pitch across the entire tensor.
void verify_slice(Tensor::Shape shape, Tensor::Strides xs, Tensor::Strides ys) {
  std::size_t count = 1;
  for (auto n : shape) count *= n;
  auto offset = [&](std::size_t i, const Tensor::Strides &strides) {
    std::size_t result = 0;
    for (auto d = shape.size(); d > 0; --d) {
      result += (i % shape[d - 1]) * strides[d - 1];
      i /= shape[d - 1];
    }
    return result;
  };
  std::vector<BF> input(offset(count - 1, xs) + 16, 0x55aa);
  std::vector<FP> expected(offset(count - 1, ys) + 16, 0xabcdef01);
  auto poison = expected;
  for (std::size_t i = 0; i < count; ++i) {
    const BF word = BF(73 * i);
    input[3 + offset(i, xs)] = word;
    expected[5 + offset(i, ys)] = FP(word) << 16;
  }
  Buffer x(input.size() * sizeof(BF)), y(expected.size() * sizeof(FP));
  x.put(input);
  y.put(poison);
  Queue q;
  Context ctx(card);
  ctx.stream = q.value;
  functional::cast(ctx, Tensor(static_cast<BF *>(x.data) + 3, shape, bf, card, xs),
                   Tensor(static_cast<FP *>(y.data) + 5, shape, fp, card, ys));
  check(cnrtQueueSync(q.value));
  require(x.get<BF>() == input && y.get<FP>() == expected, "sliced cast or guard mismatch");
}

void exclusions() {
  Queue q;
  Context ctx(card);
  ctx.stream = q.value;
  auto &r = sdk::global_registry();
  Buffer x(4096), y(8192);
  Tensor a(x.data, {2, 64}, bf, card), b(y.data, {2, 64}, fp, card, {65, 1});
  auto reject = [&](const Tensor &src, const Tensor &dst) {
    require(!r.can_prepare<Cast>(ctx, {src, dst}, {}, pitched), "accepted unsupported layout");
  };
  reject(a, a);
  reject(b, a);
  reject(a, Tensor(y.data, {2, 64}, fp, card));
  reject(a, Tensor(y.data, {2, 64}, fp, card, {63, 1}));
  reject(a, Tensor(y.data, {2, 64}, fp, card, {129, 2}));
  reject(Tensor(x.data, {2, 64}, bf, card, {65, 1}), b);
  reject(Tensor(x.data, {2, 64}, DataType::kFloat16, card), b);
  reject(a, Tensor(static_cast<char *>(y.data) + 1, {2, 64}, fp, card, {65, 1}));
  reject(Tensor(x.data, {2, 63}, bf, card), Tensor(y.data, {2, 63}, fp, card, {65, 1}));
  require(!r.can_prepare<Cast>(Context(card), {a, b}, {}, pitched), "accepted null queue");
}
} // namespace

int main() try {
  identify();
  infini::rt::set_runtime_device_type(card.type());
  exclusions();
  verify_slice({768, 16, 72}, {3456, 72, 1}, {1152, 72, 1});
  verify_slice({1, 355, 24, 256}, {0, 12288, 512, 1}, {0, 6144, 256, 1});
  verify_slice({65, 1025}, {1033, 1}, {1029, 1});
  verify_slice({3, 37, 65}, {2560, 66, 1}, {2405, 65, 1});
  verify(8, 11008, 4096, 32);
  verify(7, 1025, 4095, 6);
  verify(3, 64, 65, 2);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
