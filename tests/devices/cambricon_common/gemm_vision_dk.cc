#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Gemm = contracts::Gemm;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr std::size_t heads = 16, guard = 128;
constexpr Word poison = 0x7fc1, one = 0x3f80;

enum class Scores { Independent, Expanded, Singleton, Matrix };

// Backpropagation through Q K^T submits Q^T dS, producing dK^T.
// The physical Q layout is [token, head, channel]. Every column of dS
// selects one token, so the exact result is known without a GEMM oracle.
void check_dk(Device device, std::size_t tokens, std::size_t width, Scores layout) {
  const std::size_t pitch = heads * width, elements = tokens * pitch;
  const std::size_t matrices = layout == Scores::Independent ? heads : 1;
  const std::size_t square = tokens * tokens;
  Buffer q((elements + 2 * guard) * sizeof(Word)), dk(q.bytes);
  Buffer ds((matrices * square + 2 * guard) * sizeof(Word));
  const auto query = [&](std::size_t offset) {
    return Tensor(static_cast<Word *>(q.data) + offset, {heads, width, tokens}, bf16, device,
                  {static_cast<Tensor::Stride>(width), 1, static_cast<Tensor::Stride>(pitch)});
  };
  const auto scores = [&](std::size_t offset) {
    auto *data = static_cast<Word *>(ds.data) + offset;
    if (layout == Scores::Matrix)
      return Tensor(data, {tokens, tokens}, bf16, device);
    const std::size_t batch = layout == Scores::Singleton ? 1 : heads;
    return Tensor(data, {batch, tokens, tokens}, bf16, device,
                  {static_cast<Tensor::Stride>(matrices == 1 ? 0 : square),
                   static_cast<Tensor::Stride>(tokens), 1});
  };
  const auto result = [&](void *ptr) {
    return Tensor(ptr, {heads, width, tokens}, bf16, device);
  };
  Queue first, second;
  Context context(device);
  context.stream = first.value;
  Gemm::Attrs attrs{};
  attrs.alpha = 1.f;
  auto plan = sdk::global_registry().prepare<Gemm>(
      context, {query(guard), scores(guard), result(static_cast<Word *>(dk.data) + guard)}, attrs);
  require(plan.provider_id() == std::string("pilot.cambricon.gemm.0:") + Gemm::hash,
          "expected CNNL Gemm for vision dK");
  Buffer workspace(plan.workspace_size_in_bytes());
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = workspace.bytes;

  for (std::size_t pass = 0; pass < 2; ++pass) {
    context.stream = pass ? second.value : first.value;
    const auto offset = guard + pass;
    auto a = query(offset), b = scores(offset), y = result(static_cast<Word *>(dk.data) + offset);
    auto changed = attrs;
    changed.alpha = -1.f;
    require(!plan.run_if_supported(context, {a, b, y}, changed), "accepted changed alpha");
    Tensor packed(a.data(), {heads, width, tokens}, bf16, device);
    require(!plan.run_if_supported(context, {packed, b, y}, attrs), "accepted changed Q strides");
    require(!plan.run_if_supported(context, {a, b, result(a.data())}, attrs), "accepted Q alias");
    auto *overlap = static_cast<Word *>(ds.data) + offset + 1;
    require(!plan.run_if_supported(context, {a, b, result(overlap)}, attrs), "accepted dS overlap");

    std::vector<Word> x(q.bytes / sizeof(Word), poison), w(ds.bytes / sizeof(Word), poison);
    std::vector<Word> expected(dk.bytes / sizeof(Word), poison);
    dk.put(expected);
    std::fill_n(w.begin() + offset, matrices * square, Word{0});
    for (std::size_t i = 0; i < elements; ++i)
      x[offset + i] = static_cast<Word>(0x3e00 + (i * 137 + pass * 19) % 509);
    const auto selected = [&](std::size_t h, std::size_t j) {
      return j + 1 == tokens ? j : (j * 17 + h * 13 + pass) % tokens;
    };
    for (std::size_t h = 0; h < heads; ++h) {
      const auto matrix = matrices == 1 ? 0 : h;
      for (std::size_t j = 0; j < tokens; ++j) {
        const auto k = selected(matrix, j);
        w[offset + matrix * square + k * tokens + j] = one;
        for (std::size_t i = 0; i < width; ++i)
          expected[offset + (h * width + i) * tokens + j] = x[offset + k * pitch + h * width + i];
      }
    }
    q.put(x);
    ds.put(w);
    plan.run(context, {a, b, y}, attrs);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(context.stream)));
    require(dk.get<Word>() == expected, "incorrect dK or guard corruption");
    require(q.get<Word>() == x && ds.get<Word>() == w, "modified Q or dS");
    // A direct dS^T Q submission writes [head, token, channel]. Also
    // exercise Q expanded from a single head, retaining the token pitch.
    if (layout == Scores::Independent && tokens == 1025) {
      Tensor transposed(b.data(), {heads, tokens, tokens}, bf16, device,
                        {b.stride(0), 1, b.stride(1)});
      Tensor direct(y.data(), {heads, tokens, width}, bf16, device);
      for (bool shared_query : {false, true}) {
        Tensor input(a.data(), {heads, tokens, width}, bf16, device,
                     {shared_query ? 0 : a.stride(0), a.stride(2), 1});
        Gemm::Args args{transposed, input, direct};
        auto direct_plan = sdk::global_registry().prepare<Gemm>(context, args, attrs);
        require(direct_plan.provider_id() == plan.provider_id(), "unexpected direct dK provider");
        Buffer scratch(direct_plan.workspace_size_in_bytes());
        auto direct_context = context;
        direct_context.workspace = scratch.data;
        direct_context.workspace_size_in_bytes = scratch.bytes;
        std::vector<Word> reference(expected.size(), poison);
        dk.put(reference);
        for (std::size_t h = 0; h < heads; ++h)
          for (std::size_t j = 0; j < tokens; ++j) {
            const auto k = selected(h, j);
            const auto src = offset + k * pitch + (shared_query ? 0 : h * width);
            const auto dst = offset + (h * tokens + j) * width;
            std::copy_n(x.begin() + src, width, reference.begin() + dst);
          }
        direct_plan.run(direct_context, args, attrs);
        check(cnrtQueueSync(static_cast<cnrtQueue_t>(direct_context.stream)));
        require(dk.get<Word>() == reference, "incorrect direct dK or guard corruption");
        require(q.get<Word>() == x && ds.get<Word>() == w, "direct dK modified inputs");
        std::cout << "direct width=" << width << " shared_query=" << shared_query
                  << " offset=" << offset << " exact=" << elements << std::endl;
      }
    }
    std::cout << plan.provider_id() << " tokens=" << tokens << " width=" << width
              << " layout=" << static_cast<int>(layout) << " offset=" << offset
              << " exact=" << elements << std::endl;
  }
}
} // namespace

int main() try {
  use_isolated_card();
  const Device device(Device::Type::kCambricon, 0);
  for (auto width : {64, 128})
    for (auto layout : {Scores::Independent, Scores::Expanded, Scores::Singleton, Scores::Matrix})
      check_dk(device, 1025, width, layout);
  for (auto length : {1024, 1026})
    check_dk(device, length, 128, Scores::Independent);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
