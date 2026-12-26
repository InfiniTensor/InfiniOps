#include "device.h"
#include <infini/ops/contracts/embedding.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Embedding = contracts::Embedding;
using Word = std::uint16_t;
constexpr std::size_t vocab = 263;

struct Binding {
  std::size_t offset;
  std::vector<std::int64_t> ids;
  std::vector<Word> table, expected;
  Buffer input, weight, output;

  Binding(std::size_t n, std::size_t width, std::size_t shift)
      : offset(shift), ids(n + 2, -1), table(vocab * width + 2),
        expected(n * width + 2, 0xa5a5), input(ids.size() * sizeof(ids[0])),
        weight(table.size() * sizeof(Word)), output(expected.size() * sizeof(Word)) {
    // Rebind with a different table, different indices and one-element offsets.
    for (std::size_t i = 0; i < table.size(); ++i)
      table[i] = Word((i * 173) ^ (i >> 9) ^ (shift * 0x5555));
    constexpr Word special[] = {0, 0x8000, 1, 0x807f, 0x7f80, 0xff80, 0x7fc1, 0x7fa1};
    std::copy_n(special, 8, table.begin() + offset);
    auto clean = expected;
    for (std::size_t i = 0; i < n; ++i) {
      // Alternate adjacent runs with nonadjacent hot rows, including padding.
      auto row = shift ? (i % 7 == 0 ? vocab - 1 : i % 3) : (i / 8 * 67) % vocab;
      if (i == 0) row = 0;
      ids[offset + i] = std::int64_t(row);
      std::copy_n(table.data() + offset + row * width, width, expected.data() + offset + i * width);
    }
    input.put(ids);
    weight.put(table);
    output.put(clean);
  }

  Embedding::Args views(Device device, std::size_t n, std::size_t width) {
    return {Tensor(static_cast<std::int64_t *>(input.data) + offset, {1, n}, DataType::kInt64, device),
            Tensor(static_cast<Word *>(weight.data) + offset, {vocab, width}, DataType::kBFloat16, device),
            Tensor(static_cast<Word *>(output.data) + offset, {1, n, width}, DataType::kBFloat16, device)};
  }

  void verify() const {
    require(input.get<std::int64_t>() == ids, "modified indices");
    require(weight.get<Word>() == table, "modified table");
    require(output.get<Word>() == expected, "wrong row bits, order or guard");
  }
};

void exercise(const Context &first, const Context &second, std::size_t n, std::size_t width) {
  Binding a(n, width, 0), b(n, width, 1);
  const auto x = a.views(first.device, n, width);
  const auto y = b.views(second.device, n, width);
  Embedding::Attrs attrs;
  attrs.padding_idx = 0;
  attrs.scale_grad_by_freq = true;
  attrs.sparse = true;
  auto plan = functional::prepare_embedding_args(first, x, attrs);
  require(!plan.workspace_size_in_bytes(), "unexpected dense workspace");
  plan.run(first, x);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(first.stream)));
  a.verify();

  for (const auto *ptr : {y.input.data(), y.weight.data()}) {
    const Tensor alias(const_cast<void *>(ptr), {1, n, width}, DataType::kBFloat16, second.device);
    const Embedding::Args bad{y.input, y.weight, alias};
    bool rejected = false;
    try {
      plan.run(second, bad);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "accepted overlapping output");
  }
  plan.run(second, y);
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(second.stream)));
  a.verify();
  b.verify();
}
} // namespace

int main() {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue a, b;
  Context first(Device(Device::Type::kCambricon, 0)), second(first.device);
  first.stream = a.value;
  second.stream = b.value;
  for (auto n : {1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1025})
    exercise(first, second, n, 5120);
  for (auto width : {5119, 5121})
    exercise(first, second, 17, width);
  std::cout << "EMBEDDING_ROWS_PASS\n";
}
