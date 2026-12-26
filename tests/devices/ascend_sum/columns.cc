#include <infini/ops/contracts/sum.h>
#include "../ascend_common/device_fixture.h"

#include <acl/acl.h>
#include <algorithm>
#include <iostream>
#include <random>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Sum = contracts::Sum;
using Words = std::vector<uint16_t>;
using Axes = std::vector<int64_t>;
const Policy columns{"ascend_vector.ascend.reduction.sum.striped"};
constexpr auto bf = DataType::kBFloat16;
constexpr size_t rows = 4096, guard = 128;

Words inputs(size_t width, size_t offset, unsigned seed) {
  Words x(guard + rows * width + guard, 0xdead);
  std::mt19937 gen(seed);
  for (size_t j = 0; j < width; ++j) {
    auto p = x.data() + offset + j * rows;
    // Widely separated exponents expose changes of FP32 reduction order.
    for (size_t i = 0; i < rows; ++i)
      p[i] = (gen() & 0x807f) | ((100 + gen() % 48) << 7);
    if (j >= width / 2) continue;
    std::fill_n(p, rows, 0);
    switch (j) {
      case 0: p[rows - 1] = 0x3f80; break;
      case 1: std::fill_n(p, rows, 0x8000); break;
      case 2: std::fill_n(p, rows, 1); break;
      case 3: p[0] = 0x7f80; break;
      case 4: p[0] = 0xff80; break;
      case 5: p[85] = 0x7f80; p[86] = 0xff80; break;
      case 6: p[1] = 0x7f81; p[4042] = 0xffc4; break;
      case 7: std::fill_n(p, rows, 0x7f7f); break;
      case 8: p[0] = 0x3f80; p[4095] = 0x3b80; break;
      case 9: p[0] = 0x3f80; p[4095] = 0x3c40; break;
      case 10: p[0] = 0x5380; p[1] = 0xd380; p[64] = 0x3f80; break;
      default: {
        const size_t span = 4u << (gen() % 11);
        p += gen() % (rows / span) * span;
        size_t a = gen() % span, b = gen() % span, c = gen() % span;
        while (a == b) b = gen() % span;
        while (a == c || b == c) c = gen() % span;
        p[a] = 0x5380;
        p[b] = 0xd380;
        p[c] = 0x3f80;
      }
    }
  }
  return x;
}

void exercise(Context first, Context second, size_t width, bool keep) {
  auto shape = keep ? Tensor::Shape{1, width} : Tensor::Shape{width};
  Sum::Attrs attrs{Axes{keep ? 0 : -2}, keep};
  auto args = [&](void *x, void *y) {
    return Sum::Args{Tensor(x, {rows, width}, bf, first.device, {1, rows}),
                     Tensor(y, shape, bf, first.device)};
  };
  auto meta = args(nullptr, nullptr);
  auto plan = functional::prepare_sum_args(first, meta, attrs, columns);
  auto baseline = functional::prepare_sum_args(first, meta, attrs);
  require(plan.provider_id() == columns.provider_id && !plan.workspace_size_in_bytes() &&
          !plan.capture_safe(), "unexpected column plan");
  require(baseline.provider_id() == std::string("ascend.aclnn.sum:") + Sum::hash &&
          baseline.workspace_size_in_bytes() == rows * width * 2, "unexpected default Sum");
  for (size_t offset : {guard, size_t{1}}) {
    auto ctx = offset == guard ? first : second;
    auto stream = static_cast<rt::Stream>(ctx.stream);
    auto x = inputs(width, offset, 22 + offset + keep);
    Words init(guard + width + guard, 0x55aa);
    Buffer<uint16_t> input(stream, x), ref(stream, init), out(stream, init);
    Buffer<uint16_t> workspace(stream, Words(rows * width, 0));
    auto ptr = [&](auto &b) {
      return static_cast<uint16_t *>(b.view(ctx.device, {1}, bf).data()) + offset;
    };
    auto a = args(ptr(input), ptr(out));
    for (size_t displacement : {size_t{0}, rows * width - 1}) {
      auto overlap = args(ptr(input), ptr(input) + displacement);
      require(!functional::can_prepare_sum(ctx, overlap, attrs, columns), "alias prepared");
      bool rejected = false;
      try { plan.run(ctx, overlap); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "alias rebound");
    }
    auto unaligned = args(reinterpret_cast<unsigned char *>(ptr(input)) + 1, ptr(out));
    require(!functional::can_prepare_sum(ctx, unaligned, attrs, columns), "odd byte accepted");
    auto staged = ctx;
    staged.workspace = workspace.view(ctx.device, {1}, bf).data();
    staged.workspace_size_in_bytes = baseline.workspace_size_in_bytes();
    baseline.run(staged, args(ptr(input), ptr(ref)));
    auto expected = ref.read();
    require(expected[offset] == 0x3f80 && expected[offset + 1] == 0 &&
            expected[offset + 8] == 0x3f80 && expected[offset + 9] == 0x3f82 &&
            expected[offset + 10] == 0x3f80, "reference order or rounding changed");
    for (size_t i = 0; i < init.size(); ++i)
      if (i < offset || i >= offset + width) require(expected[i] == init[i], "baseline guard");
    input.compare(x);
    plan.run(ctx, a);
    out.compare(expected);
    input.compare(x);
    std::cout << "PASS " << width << " keep=" << keep << " offset=" << offset
              << " provider=" << plan.provider_id() << std::endl;
  }
}

void ownership(Context primary) {
  const auto device = primary.device;
  const auto stream = static_cast<rt::Stream>(primary.stream);
  const size_t width = 1152;
  Words input(rows * width, 0), initial(width, 0x55aa);
  Buffer<uint16_t> x(stream, input), y(stream, initial);
  auto xt = x.view(device, {rows, width}, bf);
  Sum::Args args{Tensor(xt.data(), {rows, width}, bf, device, {1, rows}),
                 y.view(device, {width}, bf)};
  Sum::Attrs attrs{Axes{0}, false};
  aclrtContext original = nullptr, other = nullptr;
  require(aclrtGetCurrentContext(&original) == ACL_SUCCESS && original, "current ACL context");
  auto plan = functional::prepare_sum_args(primary, args, attrs, columns);
  auto probe = [&](const Context &ctx, bool local, bool bound) {
    uint32_t flag = 0;
    const auto status = aclrtGetStreamOverflowSwitch(ctx.stream, &flag);
    const bool eligible = bool(functional::can_prepare_sum(ctx, args, attrs, columns));
    bool valid = true;
    try { plan.validate_execution(ctx, args); }
    catch (const std::invalid_argument &) { valid = false; }
    std::cout << "OWNER query=" << status << " prepare=" << eligible
              << " rebind=" << valid << std::endl;
    require((status == ACL_SUCCESS) == local && eligible == local && valid == bound,
            "ACL stream or prepared context mismatch");
  };
  probe(primary, true, true);
  require(aclrtCreateContext(&other, int(device.index())) == ACL_SUCCESS && other != original,
          "second ACL context");
  Context foreign(device);
  require(aclrtCreateStream(&foreign.stream) == ACL_SUCCESS, "second ACL stream");
  probe(foreign, true, false);
  probe(primary, false, false);
  require(aclrtSetCurrentContext(original) == ACL_SUCCESS, "restore original");
  probe(foreign, false, false);
  require(aclrtSetCurrentContext(other) == ACL_SUCCESS, "select second");
  require(aclrtDestroyStream(foreign.stream) == ACL_SUCCESS, "release second stream");
  require(aclrtDestroyContext(other) == ACL_SUCCESS, "release second context");
  require(aclrtSetCurrentContext(original) == ACL_SUCCESS, "select original");
  probe(primary, true, true);
  x.compare(input);
  y.compare(initial);
}

void boundaries(const Context &ctx) {
  auto accepts = [&](size_t h, size_t w, Tensor::Strides strides, DataType t = bf,
                     int64_t axis = 0, int pitch = 1) {
    Sum::Args args{Tensor(nullptr, {h, w}, t, ctx.device, strides),
                   Tensor(nullptr, {axis == 0 ? w : h}, t, ctx.device, {pitch})};
    return bool(functional::can_prepare_sum(ctx, args, {Axes{axis}, false}, columns));
  };
  for (size_t w : {1152, 4304}) {
    for (size_t h : {4095, 4097})
      require(!accepts(h, w, {1, Tensor::Stride(h)}), "row boundary");
    require(!accepts(rows, w - 1, {1, rows}) && !accepts(rows, w + 1, {1, rows}), "width boundary");
    require(!accepts(rows, w, {Tensor::Stride(w), 1}) && !accepts(rows, w, {1, rows + 1}) &&
            !accepts(rows, w, {0, rows}) && !accepts(rows, w, {1, rows}, bf, 1) &&
            !accepts(rows, w, {1, rows}, bf, 0, 2), "layout boundary");
    for (auto t : {DataType::kFloat16, DataType::kFloat32})
      require(!accepts(rows, w, {1, rows}, t), "dtype boundary");
  }
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: ascend_column_sum ISOLATED_DEVICE_INDEX");
  Context first(select_device(std::stoi(argv[1]))), second(first.device);
  Stream s, t;
  first.stream = s.value;
  second.stream = t.value;
  boundaries(first);
  ownership(first);
  for (size_t width : {1152, 4304})
    for (bool keep : {true, false}) exercise(first, second, width, keep);
  std::cout << "COLUMN_SUM_OK\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
