// The same public-API program can be compiled against the frozen old SDK.
// Numerical references are independent of the imported provider classes.
#include <infini/ops.h>
#if __has_include(<infini/ops/functional.h>)
#include <infini/ops/functional.h>
#define INFINIOPS_TEST_FUNCTIONAL 1
#endif
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace infini::ops;
namespace {
const Device cpu{Device::Type::kCpu};
Tensor view(void *data, Tensor::Shape shape,
            DataType dtype = DataType::kFloat32) {
  return Tensor(data, std::move(shape), dtype, cpu);
}
template <class T>
void equal(const std::vector<T> &actual, std::initializer_list<double> expected,
           const char *name) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name);
  std::size_t i = 0;
  for (double value : expected) {
    if (!std::isfinite(double(actual[i])) ||
        std::abs(double(actual[i++]) - value) > 2e-5)
      throw std::runtime_error(std::string(name) + " numerical mismatch");
  }
  std::cout << "PASS " << name << '\n';
}
template <class Key> Config config() {
  return Key::DefaultConfig(Device::Type::kCpu);
}
} // namespace

int main() {
  try {
    Handle handle;
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8}, out(4, -99);
    auto x = view(a.data(), {2, 2}), y = view(b.data(), {2, 2});
    auto z = view(out.data(), {2, 2});
    Add::Call(handle, config<Add>(), x, y, 2.0, z);
    equal(out, {11, 14, 17, 20}, "add");
    auto prepared = Add::Make(config<Add>(), x, y, 2.0, z);
    (*prepared)(handle, x, y, 2.0, z);
    equal(out, {11, 14, 17, 20}, "add_prepared");
    Add::Call(handle, config<Add>(), x, y, x); // original legal exact alias
    equal(a, {6, 8, 10, 12}, "add_alias");
    a = {1, 2, 3, 4};
    Mul::Call(handle, config<Mul>(), x, y, z);
    equal(out, {5, 12, 21, 32}, "mul_tensor");
    Mul::Call(handle, config<Mul>(), x, 2.0, z);
    equal(out, {2, 4, 6, 8}, "mul_scalar");
    Fill::Call(handle, config<Fill>(), x, 7.0, z);
    equal(out, {7, 7, 7, 7}, "fill");
    if (Fill::CanMake(config<Fill>(), x, y, z))
      throw std::runtime_error("Tensor-valued Fill was incorrectly enabled");
    std::vector<double> converted(4, -99);
    Cast::Call(handle, config<Cast>(), x,
               view(converted.data(), {2, 2}, DataType::kFloat64));
    equal(converted, {1, 2, 3, 4}, "cast");
    std::vector<float> joined(8, -99);
    Cat::Call(handle, config<Cat>(), std::vector<Tensor>{x, y}, int64_t{0},
              view(joined.data(), {4, 2}));
    equal(joined, {1, 2, 3, 4, 5, 6, 7, 8}, "cat");
    Gemm::Call(handle, config<Gemm>(), x, y, z);
    equal(out, {19, 22, 43, 50}, "gemm");
    std::vector<int64_t> indices{1, 0};
    Embedding::Call(handle, config<Embedding>(),
                    view(indices.data(), {2}, DataType::kInt64), x, z);
    equal(out, {3, 4, 1, 2}, "embedding");
    std::vector<float> signed_input{-1, 0, 1, 2};
    auto signed_view = view(signed_input.data(), {2, 2});
    Relu::Call(handle, config<Relu>(), signed_view, z);
    equal(out, {0, 0, 1, 2}, "relu");
    Silu::Call(handle, config<Silu>(), signed_view, z);
    equal(out,
          {-1.0 / (1 + std::exp(1.0)), 0, 1.0 / (1 + std::exp(-1.0)),
           2.0 / (1 + std::exp(-2.0))},
          "silu");
    std::vector<float> fused_input{1, 2, 3, 4}, fused_out(2, -99);
    SiluAndMul::Call(handle, config<SiluAndMul>(),
                     view(fused_input.data(), {1, 4}),
                     view(fused_out.data(), {1, 2}));
    equal(fused_out, {3.0 / (1 + std::exp(-1.0)), 8.0 / (1 + std::exp(-2.0))},
          "silu_and_mul");
    std::vector<float> norm_input{3, 4}, weight{2, 1}, norm_out(2, -99);
    auto n = view(norm_input.data(), {1, 2}), w = view(weight.data(), {2});
    auto no = view(norm_out.data(), {1, 2});
    RmsNorm::Call(handle, config<RmsNorm>(), n, w, 0.0f, no);
    equal(norm_out, {6 / std::sqrt(12.5), 4 / std::sqrt(12.5)}, "rms_norm");
    RowL2Normalize::Call(handle, config<RowL2Normalize>(), n, 0.0, no);
    equal(norm_out, {0.6, 0.8}, "row_l2_normalize");
    std::vector<float> rope_input{1, 2, 3, 4, 5, 6, 7, 8}, sine{0, 0, 1, 1},
        cosine{1, 1, 0, 0};
    std::vector<float> rope_out(8, -99);
    std::vector<int64_t> positions{0, 1};
    SeparateTableRope::Call(
        handle, config<SeparateTableRope>(), view(rope_input.data(), {2, 1, 4}),
        view(positions.data(), {2}, DataType::kInt64),
        view(sine.data(), {2, 2}), view(cosine.data(), {2, 2}), true,
        view(rope_out.data(), {2, 1, 4}));
    equal(rope_out, {1, 2, 3, 4, -7, -8, 5, 6}, "separate_table_rope");
    // The new functional entry remains installed alongside the legacy API.
#if defined(INFINIOPS_TEST_FUNCTIONAL)
    functional::add(Context(cpu), x, y, z);
    equal(out, {6, 8, 10, 12}, "functional_add");
#endif
    std::cout << "PASS native_cpu_operators=13\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
