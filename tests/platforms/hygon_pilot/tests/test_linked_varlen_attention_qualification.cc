#include "../../../../providers/hygon/dtk/linked_varlen_attention/qualification.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnVarlenFunc;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  const Device device(Device::Type::kHygon, 0);
  const Context context(device);
  const auto args = [&](Tensor::Size blocks, Tensor::Size block_size) {
    const auto dtype = DataType::kFloat16;
    const auto shape = block_size ? Tensor::Shape{blocks, block_size, 2, 64}
                                  : Tensor::Shape{128, 2, 64};
    const Tensor q(nullptr, {17, 4, 64}, dtype, device);
    const Tensor kv(nullptr, shape, dtype, device);
    const Tensor lengths(nullptr, {2}, DataType::kInt32, device);
    Contract::Args result{q, kv, kv, lengths, lengths, q};
    if (block_size)
      result.block_table.emplace(Tensor(nullptr, {1, 1}, DataType::kInt32, device));
    return result;
  };
  Contract::Attrs attrs;
  attrs.max_seqlen_q = 17;
  attrs.max_seqlen_k = 32;
  const auto qualified = [&](const Contract::Args &value) {
    require(bool(Contract::validate(context, value, attrs, false)),
            "fixture must reach vendor qualification through the public contract");
    return bool(hygon::qualify_linked_varlen_attention(value, attrs));
  };
  auto packed = args(0, 0);
  require(qualified(packed), "packed input must qualify");
  require(qualified(args(4, 64)), "a physical page can pass through");
  require(qualified(args(4, 128)), "two physical pages per logical block must qualify");
  require(!qualified(args(4, 96)), "logical blocks must divide into complete physical pages");
  require(!qualified(args(Tensor::Size{1} << 30, 128)), "physical page count must fit in int32");
  packed.alibi_slopes.emplace(Tensor(nullptr, {4}, DataType::kFloat32, device));
  require(!qualified(packed), "ALiBi is outside the linked vendor domain");
  packed.alibi_slopes.reset();
  packed.softmax_lse.emplace(Tensor(nullptr, {4, 17}, DataType::kFloat32, device));
  require(!qualified(packed), "LSE is outside the linked vendor domain");
  packed.softmax_lse.reset();
  attrs.window_size[1] = std::int64_t{1} + std::numeric_limits<int>::max();
  require(!qualified(packed), "a vendor window cannot narrow silently");
  attrs.window_size[1] = -1;
  attrs.softmax_scale = static_cast<double>(std::numeric_limits<float>::max()) * 2;
  require(!qualified(packed), "a vendor scale cannot overflow float32");
  std::cout << "HYGON_LINKED_VARLEN_ATTENTION_QUALIFICATION_PASSED\n";
}
