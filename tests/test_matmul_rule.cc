#include <infini/ops/contracts/matmul.h>

#include <iostream>
#include <stdexcept>

int main() {
  using namespace infini::ops;
  using Contract = contracts::Matmul;
  const auto device = Device(Device::Type::kCpu);
  const Context context(device);
  const auto dtype = DataType::kFloat32;
  const auto view = [&](const Tensor::Shape &shape) { return Tensor(nullptr, shape, dtype, device); };
  const auto expect = [&](const Contract::Args &args, bool allowed, const char *message,
                          Contract::Attrs attrs = {}, bool execution = false) {
    if (static_cast<bool>(Contract::validate(context, args, attrs, execution)) != allowed)
      throw std::runtime_error(message);
  };

  try {
    expect({view({2, 3}), view({3, 4}), view({2, 4})}, true, "matrix product");
    expect({view({3}), view({3}), view({})}, true, "scalar vector dot product");
    expect({view({3}), view({3}), view({1})}, false, "dot product with a rank-one output");
    expect({view({3}), view({2, 1, 3, 4}), view({2, 1, 4})}, true, "vector on the left");
    expect({view({2, 1, 4, 3}), view({3}), view({2, 1, 4})}, true, "vector on the right");
    expect({view({2, 1, 4, 3}), view({5, 3, 6}), view({2, 5, 4, 6})}, true,
           "right-aligned batch broadcast with rank difference");
    expect({view({2, 3, 4, 3}), view({5, 3, 6}), view({2, 5, 4, 6})}, false,
           "incompatible batch broadcast");
    expect({view({2, 1, 4, 3}), view({5, 3, 6}), view({2, 1, 4, 6})}, false,
           "wrong output batch size");
    expect({view({2, 3}), view({4, 2}), view({2, 2})}, false, "reduction mismatch");
    expect({view({2, 0}), view({0, 2}), view({2, 2})}, false, "zero reduction extent");
    expect({view({0, 3}), view({3, 2}), view({0, 2})}, false, "zero output extent");
    expect({view({}), view({3}), view({3})}, false, "scalar operand");

    const auto left = view({2, 2});
    const auto half = Tensor(nullptr, {2, 2}, DataType::kFloat16, device);
    expect({left, half, left}, false, "mixed storage dtypes");
    expect({half, half, half}, false, "full FP32 precision with half storage", {true});
    expect({left, left, left}, true, "full FP32 precision with float32 storage", {true});
    expect({left, left, left}, false, "execution requires storage", {}, true);
    const auto broadcast = Tensor(nullptr, {2, 2}, dtype, device, {0, 1});
    expect({broadcast, left, left}, true, "zero-stride input");
    expect({left, left, broadcast}, false, "internally overlapping output");
    const auto reversed = Tensor(nullptr, {2, 2}, dtype, device, {-2, 1});
    expect({reversed, left, left}, false, "negative stride");
    const auto huge_k = rules::unary_detail::max_span / 2 + 1;
    const auto huge_input = Tensor(nullptr, {2, huge_k}, dtype, device, {0, 0});
    const auto huge_other = Tensor(nullptr, {huge_k, 1}, dtype, device, {0, 0});
    expect({huge_input, huge_other, view({2, 1})}, false, "overflowing zero-stride logical size");

    float storage[12]{};
    const auto input = Tensor(storage, {2, 2}, dtype, device);
    const auto other = Tensor(storage + 4, {2, 2}, dtype, device);
    const auto out = Tensor(storage + 8, {2, 2}, dtype, device);
    expect({input, other, out}, true, "disjoint storage", {}, true);
    expect({input, other, input}, false, "exact input alias", {}, true);
    expect({input, other, Tensor(storage + 6, {2, 2}, dtype, device)}, false,
           "partial alias of the other operand", {}, true);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
