#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Word = std::uint16_t;

constexpr std::size_t heads = 16, depth = 64;
constexpr Word sentinel = 0x7fc1;
constexpr auto bf16 = DataType::kBFloat16;

// All nonzero inputs and all partial sums are small integers, exactly
// representable in both BF16 and FP32. No device rounding oracle is needed.
Word exact_word(int value) {
  const float f = static_cast<float>(value);
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return static_cast<Word>(bits >> 16);
}

struct Matrices {
  std::size_t tokens, pitch, guard;
  Buffer q, k, scores;
  Tensor left, right, result;

  Matrices(Device device, std::size_t length, std::size_t padding, std::size_t offset)
      : tokens(length), pitch(heads * depth + padding), guard(64 + offset),
        q((tokens * pitch + 2 * guard) * sizeof(Word)), k(q.bytes),
        scores((heads * tokens * tokens + 2 * guard) * sizeof(Word)),
        left(static_cast<Word *>(q.data) + guard, {heads, tokens, depth}, bf16, device,
             {depth, static_cast<std::int64_t>(pitch), 1}),
        right(static_cast<Word *>(k.data) + guard, {heads, depth, tokens}, bf16, device,
              {depth, 1, static_cast<std::int64_t>(pitch)}),
        result(static_cast<Word *>(scores.data) + guard, {heads, tokens, tokens}, bf16, device) {}

  contracts::Gemm::Args args() const { return {left, right, result}; }

  template <class Plan> void check_product(Plan &plan, Context &context, int alpha, unsigned seed) {
    std::mt19937 random(seed);
    std::vector<Word> a(q.bytes / sizeof(Word), sentinel), b(a.size(), sentinel);
    std::vector<int> values(tokens * heads * depth);
    std::vector<std::size_t> selected(tokens * heads);
    for (std::size_t i = 0; i < tokens; ++i) {
      for (std::size_t h = 0; h < heads; ++h) {
        const auto base = guard + i * pitch + h * depth;
        // Include the last reduction lane in the final row of every head.
        const auto index = i + 1 == tokens ? depth - 1 : random() % depth;
        selected[i * heads + h] = index;
        std::fill_n(a.begin() + base, depth, Word{0});
        a[base + index] = exact_word(1);
        for (std::size_t d = 0; d < depth; ++d) {
          const int v = 1 + static_cast<int>(random() % 127);
          values[(i * heads + h) * depth + d] = v;
          b[base + d] = exact_word(v);
        }
      }
    }
    q.put(a);
    k.put(b);
    std::vector<Word> output(scores.bytes / sizeof(Word), sentinel);
    scores.put(output);
    plan.run(context, args());
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(context.stream)));
    output = scores.get<Word>();
    require(q.get<Word>() == a && k.get<Word>() == b, "Gemm modified input storage");
    for (std::size_t i = 0; i < guard; ++i)
      require(output[i] == sentinel && output[output.size() - 1 - i] == sentinel,
              "Gemm wrote outside output");
    for (std::size_t h = 0; h < heads; ++h)
      for (std::size_t i = 0; i < tokens; ++i) {
        const auto d = selected[i * heads + h];
        for (std::size_t j = 0; j < tokens; ++j) {
          const auto expected = exact_word(alpha * values[(j * heads + h) * depth + d]);
          require(output[guard + (h * tokens + i) * tokens + j] == expected,
                  "wrong interleaved-head product");
        }
      }
  }
};

void run(Device device, std::size_t length, std::size_t padding, int alpha) {
  Queue first_queue, second_queue;
  Context context(device);
  context.stream = first_queue.value;
  Matrices first(device, length, padding, 0), second(device, length, padding, 1);
  functional::GemmAttrs attrs;
  attrs.alpha = static_cast<float>(alpha);
  auto plan = functional::prepare_gemm(context, first.left, first.right, first.result, attrs);
  require(plan.provider_id() == std::string("pilot.cambricon.gemm.0:") + contracts::Gemm::hash,
          "expected the CNNL Gemm provider");
  Buffer workspace(plan.workspace_size_in_bytes());
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = workspace.bytes;
  first.check_product(plan, context, alpha, 13);
  context.stream = second_queue.value;
  second.check_product(plan, context, alpha, 29);

  auto changed = attrs;
  changed.alpha = -static_cast<float>(alpha);
  require(!plan.run_if_supported(context, second.args(), changed), "plan accepted changed alpha");
  changed = attrs;
  changed.full_fp32 = true;
  require(!functional::can_prepare_gemm(context, first.args(), changed), "BF16 FullFp32 accepted");
  Tensor dense(first.q.data, {heads, length, depth}, bf16, device);
  require(!plan.run_if_supported(context, {dense, first.right, first.result}, attrs),
          "plan accepted changed strides");
  std::cout << "GEMM_HEADS " << length << ' ' << first.pitch << ' ' << alpha
            << " words=" << 2 * heads * length * length << " " << plan.provider_id() << '\n';
}
} // namespace

int main() {
  try {
    use_isolated_card();
    const Device device(Device::Type::kCambricon, 0);
    run(device, 1025, 0, 1);
    run(device, 1025, 0, -1);
    run(device, 1025, 64, 1);
    run(device, 1024, 0, 1);
    run(device, 1026, 0, 1);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
