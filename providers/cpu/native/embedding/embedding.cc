#include <infini/ops/contracts/embedding.h>

#include "submission.h"

#include <cstring>
#include <type_traits>

namespace infini::ops::cpu {
namespace {
bool overlaps(const Tensor &a, const Tensor &b) {
  const auto left = reinterpret_cast<std::uintptr_t>(a.data());
  const auto right = reinterpret_cast<std::uintptr_t>(b.data());
  const auto a_bytes = a.numel() * a.element_size();
  const auto b_bytes = b.numel() * b.element_size();
  return a_bytes && b_bytes &&
         (left <= right ? right - left < a_bytes : left - right < b_bytes);
}

template <class T>
std::uint64_t load_index(const Tensor &input, std::size_t offset) {
  T value;
  std::memcpy(&value, static_cast<const char *>(input.data()) + offset * sizeof(T), sizeof(T));
  if constexpr (std::is_signed_v<T>) {
    if (value < 0)
      throw std::out_of_range("CPU Embedding index is negative");
  }
  return static_cast<std::uint64_t>(value);
}

std::uint64_t read_index(const Tensor &input, std::size_t offset) {
  switch (input.dtype()) {
  case DataType::kInt32: return load_index<std::int32_t>(input, offset);
  case DataType::kInt64: return load_index<std::int64_t>(input, offset);
  case DataType::kUInt32: return load_index<std::uint32_t>(input, offset);
  case DataType::kUInt64: return load_index<std::uint64_t>(input, offset);
  default: throw std::invalid_argument("CPU Embedding indices must be 32/64-bit integers");
  }
}
} // namespace

const char *embedding_layout_error(const Tensor &input, const Tensor &weight, const Tensor &out, bool max_norm) {
  if (input.device().type() != Device::Type::kCpu ||
      input.device() != weight.device() || input.device() != out.device() ||
      max_norm || !input.IsContiguous() || !weight.IsContiguous() || !out.IsContiguous() ||
      (out.numel() && (!input.data() || !weight.data() || !out.data())))
    return "CPU Embedding requires contiguous same-device plain lookup";
  if (overlaps(input, out) || overlaps(weight, out))
    return "CPU Embedding output overlaps an input";
  return nullptr;
}

void submit_embedding(const Tensor &input, const Tensor &weight, const Tensor &out,
                      std::size_t num_indices, std::size_t vocab_size, std::size_t embedding_dim) {
  if (!out.numel())
    return;
  // Validate all rows before touching output, including a late invalid index.
  std::vector<std::size_t> rows(num_indices);
  for (std::size_t i = 0; i < num_indices; ++i) {
    const auto index = read_index(input, i);
    if (index >= vocab_size)
      throw std::out_of_range("CPU Embedding index exceeds weight rows");
    rows[i] = static_cast<std::size_t>(index);
  }
  const auto row_bytes = embedding_dim * weight.element_size();
  const auto *src = static_cast<const char *>(weight.data());
  auto *dst = static_cast<char *>(const_cast<void *>(out.data()));
  for (std::size_t i = 0; i < num_indices; ++i)
    std::memcpy(dst + i * row_bytes, src + rows[i] * row_bytes, row_bytes);
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::Embedding;
constexpr auto device = Device::Type::kCpu;

class EmbeddingPlan final : public sdk::Implementation<Contract> {
 public:
  explicit EmbeddingPlan(const Contract::Args &a)
      : num_indices_(a.input.numel()), vocab_size_(a.weight.size(0)), embedding_dim_(a.weight.size(1)) {}

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &) override {
    cpu::submit_embedding(a.input, a.weight, a.out, num_indices_, vocab_size_, embedding_dim_);
  }

 private:
  const std::size_t num_indices_, vocab_size_, embedding_dim_;
};

struct cpu_native_embedding final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_embedding::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_EMBEDDING_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.embedding.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.embedding";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
        if (ctx.device.type() != device || ctx.device.index() != 0 || ctx.stream)
          return Support::No("CPU Embedding requires device 0 and a null stream");
        if (const auto *reason = cpu::embedding_layout_error(a.input, a.weight, a.out, attrs.max_norm.has_value()))
          return Support::No(reason);
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<EmbeddingPlan>(a);
      },
      device});
#ifdef INFINIOPS_CPU_EMBEDDING_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_embedding)
