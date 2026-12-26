#include "device.h"
#include <infini/ops/contracts/cat.h>

#include <algorithm>
#include <iostream>
#include <numeric>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Cat = contracts::Cat;
using Word = std::uint32_t;

// Final FP32 Cat after the eleven contiguous Casts in one InternVL layer.
// The short middle slices shift the start of the largest copies by 128 bytes.
constexpr std::size_t widths[] = {
    2097152, 524288, 524288, 2097152, 16, 16, 6291456, 6291456, 6291456, 512, 512};
constexpr std::size_t rows = 8;
constexpr std::size_t tail = rows * widths[std::size(widths) - 1];
constexpr std::size_t padding = tail + 256;
constexpr Word guard = 0xa5c312ef;
constexpr auto fp32 = DataType::kFloat32;

Word pattern(std::size_t slice, std::size_t row, std::size_t k, Word seed) {
  constexpr Word edge[] = {0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000,
                           0x7fc12345, 0xffa12345, 0x7f7fffff, 0xff7fffff};
  if (k < std::size(edge)) return edge[k];
  return Word(k) * 2654435761u + Word(slice) * 213241u + Word(row) * 7369u + seed;
}

void verify() {
  const Device device(Device::Type::kCambricon, 0);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto cols = std::accumulate(std::begin(widths), std::end(widths), std::size_t{0});
  const auto count = rows * cols;
  Buffer input((count + padding) * sizeof(Word)), output(input.bytes);
  auto* src = static_cast<Word*>(input.data);
  auto* dst = static_cast<Word*>(output.data);
  auto bind = [&](std::size_t a, std::size_t b) {
    Cat::Args args{{}, Tensor(dst + b, {rows, cols}, fp32, device)};
    for (auto width : widths) {
      args.inputs.emplace_back(src + a, Tensor::Shape{rows, width}, fp32, device);
      a += rows * width;
    }
    return args;
  };
  const auto& registry = sdk::global_registry();
  auto plan = registry.prepare<Cat>(ctx, bind(128, 128), {1});
  require(plan.provider_id() == std::string("cambricon.bang.cat:") + Cat::hash, "Cat provider");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  // Only the final slice overlaps the output, by one word.
  const auto valid = bind(128, tail);
  auto invalid = valid.inputs;
  invalid.pop_back();
  invalid.emplace_back(dst + 1, Tensor::Shape{rows, tail / rows}, fp32, device);
  Cat::Args alias{invalid, valid.out};
  require(!registry.can_prepare<Cat>(ctx, alias, {1}), "accepted overlap");
  bool rejected = false;
  try {
    plan.run(ctx, alias);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "accepted rebound overlap");

  // Bound host memory to two rows of the widest slice.
  const auto largest = *std::max_element(std::begin(widths), std::end(widths));
  std::vector<Word> reference(largest), actual(largest);
  auto upload = [&](Word* p, std::size_t n) {
    check(cnrtMemcpy(p, reference.data(), n * sizeof(Word), cnrtMemcpyHostToDev));
  };
  auto compare = [&](Word* p, std::size_t n) {
    check(cnrtMemcpy(actual.data(), p, n * sizeof(Word), cnrtMemcpyDevToHost));
    require(std::equal(actual.begin(), actual.begin() + n, reference.begin()), "Cat bit mismatch");
  };
  auto run = [&](Queue& queue, std::size_t a, std::size_t b, Word seed) {
    ctx.stream = queue.value;
    for (bool checking : {false, true}) {
      std::fill(reference.begin(), reference.end(), guard);
      auto guards = [&](Word* p, std::size_t start) {
        if (checking) {
          compare(p, start);
          compare(p + start + count, padding - start);
        } else {
          upload(p, start);
          upload(p + start + count, padding - start);
        }
      };
      guards(src, a);
      guards(dst, b);
      std::size_t col = 0;
      for (std::size_t i = 0; i < std::size(widths); ++i) {
        const auto width = widths[i];
        for (std::size_t r = 0; r < rows; ++r) {
          auto* x = src + a + rows * col + r * width;
          auto* y = dst + b + r * cols + col;
          if (!checking) {
            std::fill_n(reference.begin(), width, guard);
            upload(y, width);
          }
          for (std::size_t k = 0; k < width; ++k) reference[k] = pattern(i, r, k, seed);
          if (checking) {
            compare(x, width);
            compare(y, width);
          } else {
            upload(x, width);
          }
        }
        col += width;
      }
      if (!checking) {
        plan.run(ctx, bind(a, b));
        check(cnrtQueueSync(queue.value));
      }
    }
  };
  run(first, 128, 128, 143);
  run(second, 1, 3, 571);
}
}  // namespace

int main() {
  cambricon_test::use_isolated_card();
  infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCambricon);
  verify();
  std::cout << "CAT_PACK_PASS mixed widths, guards, alias, rebind, queue switch\n";
}
