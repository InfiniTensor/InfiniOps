#include "../../../../providers/hygon/dtk/linked_kv_attention/qualification.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnWithKvcache;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  const Device device(Device::Type::kHygon, 0);
  const Context context(device);
  const auto args = [&](DataType dtype, Tensor::Size width, Tensor::Size page,
                        bool paged, Tensor::Stride query_inner,
                        Tensor::Stride lengths_stride) {
    const auto query_step = static_cast<Tensor::Stride>(width) * query_inner;
    return Contract::Args{
        Tensor(nullptr, {2, 2, 4, width}, dtype, device,
               {8 * query_step, 4 * query_step, query_step, query_inner}),
        Tensor(nullptr, {2, page, 2, width}, dtype, device),
        Tensor(nullptr, {2, page, 2, width}, dtype, device),
        Tensor(nullptr, {2, 2, 4, width}, dtype, device),
        Tensor(nullptr, {2}, DataType::kInt32, device, {lengths_stride}),
        paged ? std::make_optional(Tensor(nullptr, {2, 1}, DataType::kInt32, device))
              : std::nullopt};
  };
  const auto qualified = [&](const Contract::Args &value, const Contract::Attrs &attrs = {}) {
    require(bool(Contract::validate(context, value, attrs, false)),
            "fixture must reach vendor qualification through the public contract");
    return hygon::qualify_linked_kv_attention(value, attrs);
  };
  const auto bf16 = DataType::kBFloat16;
  const auto ordinary = args(bf16, 64, 256, false, 1, 1);
  require(bool(qualified(ordinary)), "packed dense BF16 must qualify");
  require(bool(qualified(args(DataType::kFloat16, 256, 512, true, 1, 1))),
          "largest pinned head width and multi-page extent must qualify");
  require(!qualified(args(DataType::kFloat32, 64, 256, false, 1, 1)),
          "public FP32 remains outside the linked vendor domain");
  require(!qualified(args(bf16, 264, 256, false, 1, 1)),
          "linked vendor head width has a 256 element limit");
  require(!qualified(args(bf16, 64, 64, true, 1, 1)),
          "page dimensions use the original linked provider rule");
  require(!qualified(args(bf16, 64, 256, false, 2, 1)),
          "the input inner axis must be packed");
  require(!qualified(args(bf16, 64, 256, false, 1, 2)),
          "lengths must be contiguous");
  Contract::Attrs narrowed;
  narrowed.num_splits = std::int64_t{1} + std::numeric_limits<int>::max();
  require(!qualified(ordinary, narrowed), "a vendor split count cannot narrow silently");
  narrowed.num_splits = 1;
  narrowed.softmax_scale = static_cast<double>(std::numeric_limits<float>::max()) * 2;
  require(!qualified(ordinary, narrowed), "a vendor scale cannot overflow float32");
  std::cout << "HYGON_LINKED_KV_ATTENTION_QUALIFICATION_PASSED\n";
}
