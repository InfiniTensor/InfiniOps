#include <infini/ops/contracts/square.h>
#include <infini/ops/source_provider.h>

namespace {
using namespace infini::ops;
using Op = contracts::Square;

struct Impl final : sdk::Implementation<Op> {
  void execute(const Context &, const Args &args, const Attrs &) override {
    switch (args.input.dtype()) {
    case DataType::kFloat32: return square_elements<float>(args);
    case DataType::kFloat64: return square_elements<double>(args);
    default: throw std::invalid_argument("unexpected square dtype");
    }
  }

private:
  template <class T> static void square_elements(const Args &args) {
    const auto *x = static_cast<const T *>(args.input.data());
    auto out = args.out;
    auto *y = static_cast<T *>(out.data());
    for (std::size_t i = 0; i < out.numel(); ++i) {
      const T value = x[detail::strided_offset(args.input, i)];
      y[detail::strided_offset(out, i)] = value * value;
    }
  }
};
} // namespace
INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)
