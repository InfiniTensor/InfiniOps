#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/cat.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

namespace infini::ops::sdk {
void register_hygon_dtk_cat(Registry &);
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Cat = contracts::Cat;
using Bytes = std::vector<std::uint8_t>;

struct View {
  std::vector<std::size_t> shape;
  std::vector<std::ptrdiff_t> strides;

  std::size_t span() const {
    std::size_t n = 1;
    for (std::size_t d = 0; d < shape.size(); ++d) {
      if (!shape[d]) return 0;
      n += (shape[d] - 1) * strides[d];
    }
    return n;
  }
};

struct Storage {
  Bytes host;
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  explicit Storage(std::size_t bytes) : host(bytes + 64, 0xa5) {
    void *p = nullptr;
    checked(cudaMalloc(&p, host.size()));
    data.reset(p);
  }
  void upload() {
    checked(cudaMemcpy(data.get(), host.data(), host.size(), cudaMemcpyHostToDevice));
    // Finish staging before changing the host oracle or using a nonblocking stream.
    checked(cudaStreamSynchronize(nullptr));
  }
  void verify() const {
    Bytes actual(host.size());
    checked(cudaMemcpy(actual.data(), data.get(), actual.size(), cudaMemcpyDeviceToHost));
    require(actual == host, "Cat data, guard or read-only input mismatch");
  }
};

// CPU oracle walks the *output* in logical order, selecting a source
// independently of how the device partitions the grid.
struct Sample {
  Storage a, b, dst;
  std::size_t offset;
  Cat::Args args;

  Sample(Device device, DataType type, const View &x, const View &y, const View &out,
         std::size_t axis, std::size_t bytes, unsigned shift, bool zero_pad)
      : a(x.span() * bytes), b(y.span() * bytes), dst(out.span() * bytes),
        offset(16 + shift * bytes),
        args{{Tensor(static_cast<char *>(a.data.get()) + offset, x.shape, type, device, x.strides),
              Tensor(static_cast<char *>(b.data.get()) + offset, y.shape, type, device, y.strides)},
             Tensor(static_cast<char *>(dst.data.get()) + offset, out.shape, type, device, out.strides)} {
    const std::uint16_t bits[] = {0, 0x8000, 0xff80, 0x7f80, 0x7fc1, 0x7fc2, 1, 0x7f7f};
    for (auto *s : {&a, &b}) {
      const auto n = (s->host.size() - 64) / bytes;
      for (std::size_t i = 0; i < n; ++i) {
        auto *p = s->host.data() + offset + i * bytes;
        for (std::size_t j = 0; j < bytes; ++j)
          p[j] = (i * 31 + j * 11 + i / 13 + 7 * shift + (s == &b)) & 255;
        if (type == DataType::kBool) p[0] &= 1;
        if (type == DataType::kBFloat16 && i < 8) std::memcpy(p, &bits[i], 2);
        if (zero_pad && s == &b) std::memset(p, 0, bytes);
      }
      s->upload();
    }
    dst.upload();
    for (std::size_t i = 0; i < args.out.numel(); ++i) {
      std::size_t q = i, to = 0, from_x = 0, from_y = 0;
      bool first = true;
      for (auto d = out.shape.size(); d-- > 0;) {
        auto index = q % out.shape[d];
        q /= out.shape[d];
        to += index * out.strides[d];
        from_x += index * x.strides[d];
        if (d == axis && index >= x.shape[d]) {
          first = false;
          index -= x.shape[d];
        }
        from_y += index * y.strides[d];
      }
      const auto *source = first ? a.host.data() + from_x * bytes : b.host.data() + from_y * bytes;
      std::memcpy(dst.host.data() + offset + to * bytes, source + offset, bytes);
    }
  }
  void verify() const { a.verify(); b.verify(); dst.verify(); }
};

void test(sdk::Registry &registry, const Context &ctx, DataType type, std::size_t bytes,
          const View &x, const View &y, const View &out, int dim, bool zero_pad = false) {
  const std::size_t axis = dim < 0 ? int(out.shape.size()) + dim : dim;
  Sample first(ctx.device, type, x, y, out, axis, bytes, 0, zero_pad);
  Sample second(ctx.device, type, x, y, out, axis, bytes, 1, zero_pad);
  auto plan = registry.prepare<Cat>(ctx, first.args, {dim});
  require(plan.workspace_size_in_bytes() == 0 && !plan.capture_safe(), "Cat plan policy changed");
  plan.run(ctx, first.args);
  plan.run(ctx, second.args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  first.verify();
  second.verify();

  auto changed = first.args;
  changed.inputs.pop_back();
  require(!plan.run_if_supported(ctx, changed, {dim}), "changed list accepted");
  require(!plan.run_if_supported(ctx, first.args, {dim + 1}), "changed axis accepted");
  if (x.shape != y.shape || x.strides != y.strides) {
    const Cat::Args reversed{{first.args.inputs[1], first.args.inputs[0]}, first.args.out};
    require(!plan.run_if_supported(ctx, reversed, {dim}), "changed input metadata accepted");
  }
  if (x.span()) {
    const auto alias = Tensor(static_cast<char *>(first.a.data.get()) + first.offset,
                              out.shape, type, ctx.device, out.strides);
    require(!plan.run_if_supported(ctx, {first.args.inputs, alias}, {dim}), "overlapping output accepted");
  }
}

// rotate_half consumes a dense negation and a slice of the original Q/K.
// The slice may still have token-major storage after transposing the heads.
void half_views(sdk::Registry &registry, const Context &ctx, std::size_t h,
                std::size_t t, std::size_t w, bool interleaved) {
  const auto width = std::ptrdiff_t(w);
  const auto plane = std::ptrdiff_t(t * w);
  const auto volume = std::ptrdiff_t(h * t * w);
  const View x{{1, h, t, w}, {volume, plane, width, 1}};
  const View y{x.shape, {2 * volume, interleaved ? 2 * width : 2 * plane,
                         interleaved ? std::ptrdiff_t(2 * h * w) : 2 * width, 1}};
  const View out{{1, h, t, 2 * w}, {2 * volume, 2 * plane, 2 * width, 1}};
  Sample aligned(ctx.device, DataType::kBFloat16, x, y, out, 3, 2, 0, false);
  Sample shifted(ctx.device, DataType::kBFloat16, x, y, out, 3, 2, 1, false);
  // Cover every BF16 encoding, including signaling NaNs and signed zeros.
  require(h * t * w >= 65536, "half view too short for the bit sweep");
  for (unsigned i = 0; i < 65536; ++i) {
    const auto value = static_cast<std::uint16_t>(i);
    std::memcpy(aligned.a.host.data() + aligned.offset + i * 2, &value, 2);
    const auto dst = (i / w * 2 * w + i % w) * 2;
    std::memcpy(aligned.dst.host.data() + aligned.offset + dst, &value, 2);
  }
  aligned.a.upload();
  auto plan = registry.prepare<Cat>(ctx, aligned.args, {-1});
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe(), "Cat resource policy changed");
  Stream other;
  auto rebound = ctx;
  rebound.stream = other.handle;
  plan.run(ctx, aligned.args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  plan.run(rebound, shifted.args);
  checked(cudaStreamSynchronize(other.handle));
  aligned.verify();
  shifted.verify();

  // Rebind only the right input. A cached alignment decision would now
  // use a wide load at a two-byte offset. Keep the left half unchanged.
  Cat::Args mixed{{aligned.args.inputs[0], shifted.args.inputs[1]}, aligned.args.out};
  for (std::size_t row = 0; row < h * t; ++row) {
    const auto start = (2 * row + 1) * w * 2;
    std::memcpy(aligned.dst.host.data() + aligned.offset + start,
                shifted.dst.host.data() + shifted.offset + start, 2 * w);
  }
  plan.run(rebound, mixed);
  checked(cudaStreamSynchronize(other.handle));
  aligned.verify();
  shifted.verify();

  // Both a partial overlap with the right view and a layout change must
  // be rejected before submission, even when sizes and device stay fixed.
  const Tensor overlap(static_cast<char *>(aligned.dst.data.get()) + aligned.offset + 2,
                       y.shape, DataType::kBFloat16, ctx.device, y.strides);
  const Cat::Args bad{{mixed.inputs[0], overlap}, mixed.out};
  require(!plan.run_if_supported(ctx, bad, {-1}), "overlapping right slice accepted");
  const Cat::Args changed{{mixed.inputs[0], mixed.inputs[0]}, mixed.out};
  require(!plan.run_if_supported(ctx, changed, {-1}), "changed right strides accepted");
}

void transposed_planes(sdk::Registry &registry, const Context &ctx) {
  using D = DataType;
  test(registry, ctx, D::kBFloat16, 2, {{1, 1, 1024}, {1024, 1024, 1}},
       {{1, 1024, 1024}, {1048576, 1, 1024}}, {{1, 1025, 1024}, {1049600, 1024, 1}}, 1);
  test(registry, ctx, D::kBFloat16, 2, {{1, 1, 65}, {65, 65, 1}},
       {{1, 67, 65}, {4355, 1, 67}}, {{1, 68, 65}, {4420, 65, 1}}, -2);
  for (const auto &shape : std::vector<std::vector<std::size_t>>{{1, 432, 64}, {1, 316, 128}, {1, 67, 65}}) {
    const auto rows = shape[1], cols = shape[2];
    const auto pitch = std::ptrdiff_t(cols * 2);
    const View x{shape, {std::ptrdiff_t(rows * cols), 1, std::ptrdiff_t(rows)}};
    const View out{{1, rows, cols * 2}, {std::ptrdiff_t(rows * cols * 2), pitch, 1}};
    test(registry, ctx, D::kFloat32, 4, x, x, out, -1);
    Sample s(ctx.device, D::kFloat32, x, x, out, 2, 4, 1, false);
    const std::uint32_t bits[] = {0, 0x80000000, 0x7f800000, 0xff800000, 1, 0x7fc01234, 0x7f800001};
    std::memcpy(s.a.host.data() + s.offset, bits, sizeof(bits));
    s.a.upload();
    for (std::size_t i = 0; i < sizeof(bits) / sizeof(bits[0]); ++i)
      std::memcpy(s.dst.host.data() + s.offset + i * cols * 8, bits + i, 4);
    const Cat::Args repeated{{s.args.inputs[0], s.args.inputs[0]}, s.args.out};
    auto plan = registry.prepare<Cat>(ctx, repeated, {2});
    require(!registry.can_prepare<Cat>(Context(ctx.device), repeated, {2}), "null stream accepted");
    plan.run(ctx, repeated);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    const auto expected = s.dst.host;
    for (std::size_t row = 0; row < rows; ++row) {
      auto *line = s.dst.host.data() + s.offset + row * cols * 8;
      std::memcpy(line + cols * 4, line, cols * 4);
    }
    s.verify();
    // Same plan, now two distinct addresses and a different stream.
    s.dst.host = expected;
    Stream other;
    auto rebound = ctx;
    rebound.stream = other.handle;
    plan.run(rebound, s.args);
    checked(cudaStreamSynchronize(other.handle));
    s.verify();
    Tensor padded(nullptr, {1, rows, cols}, D::kFloat32, ctx.device,
                  {std::ptrdiff_t((rows + 1) * cols), 1, std::ptrdiff_t(rows + 1)});
    require(!registry.can_prepare<Cat>(ctx, {{padded, padded}, s.args.out}, {2}),
            "over-budget padded transpose accepted");
  }
}

void cases(sdk::Registry &registry, const Context &ctx) {
  using D = DataType;
  half_views(registry, ctx, 32, 681, 64, true);
  half_views(registry, ctx, 4, 407, 128, true);
  half_views(registry, ctx, 8, 407, 128, true);
  half_views(registry, ctx, 8, 305, 128, false);
  for (std::size_t h : {4, 8}) {
    for (std::size_t t : {256, 305, 351}) {
      const auto pitch = std::ptrdiff_t(t * 128);
      const View a{{1, h, t, 128}, {1, pitch, 128, 1}};
      const View b{{1, h, t, 128}, {1, 256, std::ptrdiff_t(h * 256), 1}};
      const View out{{1, h, t, 256}, {1, pitch * 2, 256, 1}};
      test(registry, ctx, D::kBFloat16, 2, a, b, out, -1);
      test(registry, ctx, D::kBFloat16, 2, b, a, out, 3);
    }
  }
  test(registry, ctx, D::kBFloat16, 2, {{1, 8, 209, 64}, {107008, 13376, 64, 1}},
       {{1, 8, 209, 192}, {428032, 256, 2048, 1}}, {{1, 8, 209, 256}, {428032, 53504, 256, 1}}, -1);
  test(registry, ctx, D::kBool, 1, {{2, 3, 5, 3}, {0, 5, 23, 1}},
       {{2, 3, 5, 7}, {128, 0, 9, 1}}, {{2, 3, 5, 10}, {150, 50, 10, 1}}, -1);
  test(registry, ctx, D::kFloat32, 4, {{3, 17, 5}, {10, 0, 1}},
       {{3, 17, 8}, {8, 24, 1}}, {{3, 17, 13}, {221, 13, 1}}, 2);
  test(registry, ctx, D::kBFloat16, 2, {{4097, 129}, {144, 1}}, {{3, 129}, {0, 1}},
       {{4100, 129}, {129, 1}}, -2, true);
  test(registry, ctx, D::kFloat64, 8, {{13, 8}, {8, 1}}, {{5, 8}, {0, 1}},
       {{18, 8}, {8, 1}}, 0);
  // Unchanged dense, empty and small strided memcpy routes.
  test(registry, ctx, D::kInt32, 4, {{2, 1}, {1, 1}}, {{2, 2}, {2, 1}}, {{2, 3}, {3, 1}}, 1);
  test(registry, ctx, D::kFloat16, 2, {{0, 2}, {2, 1}}, {{1, 2}, {2, 1}}, {{1, 2}, {2, 1}}, 0);
  test(registry, ctx, D::kUInt8, 1, {{2, 2}, {1, 2}}, {{2, 1}, {0, 1}}, {{2, 3}, {6, 1}}, -1);
  auto tensor = [&](std::ptrdiff_t inner) {
    return Tensor(nullptr, {4097, 3}, D::kFloat32, ctx.device, {12, inner});
  };
  Cat::Args args{{tensor(1), tensor(1)}, Tensor(nullptr, {4097, 6}, D::kFloat32, ctx.device)};
  require(!registry.can_prepare<Cat>(Context(ctx.device), args, {-1}), "missing stream accepted");
  require(!registry.can_prepare<Cat>(ctx, args, {-3}), "invalid axis accepted");
  require(!registry.can_prepare<Cat>(ctx, {{tensor(2), tensor(1)}, args.out}, {-1}),
          "over-budget fallback accepted");
  auto bad_out = Tensor(nullptr, {4097, 6}, D::kFloat32, ctx.device, {5, 1});
  require(!registry.can_prepare<Cat>(ctx, {args.inputs, bad_out}, {-1}), "overlapping rows accepted");
  auto huge = Tensor(nullptr, {4097, 3}, D::kFloat32, ctx.device,
                     {std::numeric_limits<std::ptrdiff_t>::max(), 1});
  require(!registry.can_prepare<Cat>(ctx, {{huge, tensor(1)}, args.out}, {-1}), "span overflow accepted");
  auto big = Tensor(nullptr, {1u << 28, 3}, D::kFloat32, ctx.device, {12, 1});
  auto big_out = Tensor(nullptr, {1u << 28, 6}, D::kFloat32, ctx.device);
  require(!registry.can_prepare<Cat>(ctx, {{big, big}, big_out}, {-1}), "32-bit index overflow accepted");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_cat_conformance ordinal");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kHygon, ordinal));
    ctx.stream = stream.handle;
    sdk::Registry registry;
    sdk::register_hygon_dtk_cat(registry);
    registry.freeze();
    cases(registry, ctx);
    transposed_planes(registry, ctx);
    registry.clear_plan_cache();
    std::cout << "HYGON_CAT_CONFORMANCE_PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
