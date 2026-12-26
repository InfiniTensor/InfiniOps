#include "sample.h"

#include <iostream>
#include <limits>

namespace {
using namespace cat_test;

void test(Context &ctx, DataType dtype, Widths widths, unsigned rows = 8, unsigned gap = 0,
          bool repeat = false, bool zero = false, unsigned out_gap = 0, int dim = -1) {
  Sample a(ctx.device, dtype, widths, rows, gap, 0, repeat, zero, out_gap);
  Sample b(ctx.device, dtype, widths, rows, gap, 1, repeat, zero, out_gap);
  auto plan = functional::prepare_cat_args(ctx, a.args, {dim});
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(), "Cat resource policy changed");
  plan.run(ctx, a.args);
  plan.run(ctx, b.args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  a.verify();
  b.verify();
  auto changed = a.args;
  changed.inputs.pop_back();
  require(!plan.run_if_supported(ctx, changed, {dim}), "removed input accepted");
  require(!plan.run_if_supported(ctx, a.args, {dim + 1}), "different axis accepted");
  const auto &last = a.args.inputs.back();
  changed.inputs.emplace_back(a.output.at(16), last.shape(), dtype, ctx.device, last.strides());
  require(!plan.run_if_supported(ctx, changed, {dim}), "overlapping last input accepted");
}

void cases(Context &ctx) {
  using D = DataType;
  for (auto type : {D::kBFloat16, D::kFloat32}) {
    test(ctx, type, {32768, 131072, 512, 16}, 8, 0, false, false, 0, 1);
    test(ctx, type, {65536, 127, 3}, 8, 262144, true, true);
    test(ctx, type, {65537, 128, 1}, 8, 4099, true);
    test(ctx, type, {0, 80000, 0, 37, 1});
    test(ctx, type, {8192, 8192, 8192}, 8, 16);
    test(ctx, type, {32768, 1, 3}, 8, 0, true, false);
    test(ctx, type, {2047, 2048, 2049, 1023, 1024, 1025, 65536});
    test(ctx, type, {8192, 8192, 8192}, 8, 0, true);
    test(ctx, type, {32768, 32, 7}, 8, 0, false, false, 11);
    for (unsigned n : {2, 3, 16, 17, 31, 32, 33}) {
      Widths widths(n, 256);
      widths.front() = 65536;
      test(ctx, type, widths);
    }
    for (unsigned rows : {7, 9}) test(ctx, type, {16384, 128, 3}, rows);
    for (unsigned width : {16383, 16384, 16385}) test(ctx, type, {width - 128, 64, 64});
  }
  // A repeated source may be read multiple times. Keep the two tails equal.
  Sample shared(ctx.device, D::kFloat32, {32768, 32, 32});
  auto &inputs = shared.args.inputs;
  const Cat::Args repeated{{inputs[0], inputs[1], inputs[1]}, shared.args.out};
  for (std::size_t row = 0; row < 8; ++row) {
    auto *tail = shared.output.bytes.data() + 16 + (row * 32832 + 32768) * 4;
    std::memcpy(tail + 128, tail, 128);
  }
  auto shared_plan = functional::prepare_cat_args(ctx, shared.args, {-1});
  shared_plan.run(ctx, repeated);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  shared.verify();
  require(!shared_plan.run_if_supported(ctx, {{inputs[1], inputs[0], inputs[2]}, shared.args.out}, {-1}),
          "changed descriptor order accepted");

  test(ctx, D::kInt32, {32768, 32, 7});

  auto tensor = [&](std::size_t width, std::ptrdiff_t stride) {
    return Tensor(nullptr, {8, width}, D::kFloat32, ctx.device, {stride, 1});
  };
  const Cat::Args args{{tensor(65536, 65536), tensor(1024, 1024), tensor(4, 0)}, tensor(66564, 66564)};
  auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Cat>(Context(ctx.device), args, {1}), "missing stream accepted");
  require(!registry.can_prepare<Cat>(ctx, args, {-3}), "invalid axis accepted");
  require(!registry.can_prepare<Cat>(ctx, {args.inputs, tensor(66564, 66563)}, {1}), "output overlap");
  require(!registry.can_prepare<Cat>(ctx, {args.inputs, tensor(66565, 66565)}, {1}), "wrong extent");
  const auto rejected = [&](Tensor last) {
    return !registry.can_prepare<Cat>(ctx, {{args.inputs[0], args.inputs[1], last}, args.out}, {1});
  };
  require(rejected(tensor(4, std::numeric_limits<std::ptrdiff_t>::max())), "input span overflow");
  require(rejected(tensor(4, -1)), "negative stride");
  require(rejected(Tensor(nullptr, {8, 4}, D::kBFloat16, ctx.device)), "mixed types");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_cat_shards ordinal");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kHygon, ordinal));
    ctx.stream = stream.handle;
    cases(ctx);
    std::cout << "PASS cat_shards byte oracle, rebound, input and output guards, rejection\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
