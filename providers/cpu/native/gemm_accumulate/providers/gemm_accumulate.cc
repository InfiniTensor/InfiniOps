#include <infini/ops/contracts/gemm_accumulate.h>

#include <memory>

namespace {
using namespace infini::ops;
using Contract = contracts::GemmAccumulate;

struct MatrixStrides {
  std::size_t batch, row, column;
};

MatrixStrides matrix_strides(const Tensor &tensor, bool transpose = false) {
  const auto batch = tensor.ndim() == 3 ? tensor.stride(0) : 0;
  return {static_cast<std::size_t>(batch),
          static_cast<std::size_t>(tensor.stride(transpose ? -1 : -2)),
          static_cast<std::size_t>(tensor.stride(transpose ? -2 : -1))};
}

class CpuGemmAccumulate final : public sdk::Implementation<Contract> {
public:
  CpuGemmAccumulate(const Contract::Args &args, const Contract::Attrs &attrs)
      : a_(matrix_strides(args.a, attrs.trans_a)),
        b_(matrix_strides(args.b, attrs.trans_b)), y_(matrix_strides(args.y)),
        batches_(args.y.ndim() == 3 ? args.y.size(0) : 1),
        rows_(args.y.size(-2)), columns_(args.y.size(-1)),
        reduction_(args.a.size(attrs.trans_a ? -2 : -1)) {}

  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const auto *a = static_cast<const float *>(args.a.data());
    const auto *b = static_cast<const float *>(args.b.data());
    auto *y = static_cast<float *>(const_cast<void *>(args.y.data()));
    for (std::size_t batch = 0; batch < batches_; ++batch) {
      const auto *a_matrix = a + batch * a_.batch;
      const auto *b_matrix = b + batch * b_.batch;
      auto *y_matrix = y + batch * y_.batch;
      for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = 0; j < columns_; ++j) {
          auto &value = y_matrix[i * y_.row + j * y_.column];
          float result = 0.0f;
          if (attrs.alpha != 0) {
            float product = 0.0f;
            for (std::size_t k = 0; k < reduction_; ++k)
              product += a_matrix[i * a_.row + k * a_.column] *
                         b_matrix[k * b_.row + j * b_.column];
            result = attrs.alpha * product;
          }
          if (attrs.beta != 0)
            result += attrs.beta * value;
          value = result;
        }
      }
    }
  }

private:
  MatrixStrides a_, b_, y_;
  std::size_t batches_, rows_, columns_, reduction_;
};

struct cpu_native_gemm_accumulate final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_gemm_accumulate::publish(sdk::Registry &registry) {
  constexpr auto cpu = Device::Type::kCpu;
  registry.add<Contract>({"cpu.native.gemm_accumulate.f32", Contract::hash,
          [](const Context &context, const Contract::Args &, const Contract::Attrs &) {
            return context.device.type() == cpu && context.device.index() == 0 && !context.stream
                       ? Support::Yes()
                       : Support::No("CPU GEMM accumulation requires device 0 and a null stream");
          },
          [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
            return std::make_unique<CpuGemmAccumulate>(args, attrs);
          },
          cpu});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_gemm_accumulate)
