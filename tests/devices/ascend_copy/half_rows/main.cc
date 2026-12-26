#include <infini/ops/contracts/copy.h>

#include "../../ascend_common/device_fixture.h"

#include <acl/acl.h>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Copy = contracts::Copy;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr std::size_t guard = 128;
const Policy half_rows{"ascend_vector.ascend.movement.copy.half_rows"};

struct Layout {
  std::size_t heads, tokens;
  std::size_t elements() const { return heads * tokens * 128; }
  Tensor::Shape shape() const { return {1, heads, tokens, 128}; }
  Tensor::Strides strides() const {
    return {Tensor::Stride(elements() * 2), 256, Tensor::Stride(256 * heads), 1};
  }
};

// All 65536 BF16 encodings occur in each selected half for H*T >= 512.
// Also vary the other half and both guards to catch a stale base address.
std::vector<Word> values(Layout l, std::size_t pad, Word salt) {
  std::vector<Word> v(guard * 2 + pad + 2 * l.elements(), 0xdead);
  for (std::size_t row = 0; row < l.heads * l.tokens; ++row)
    for (std::size_t col = 0; col < 256; ++col) {
      auto i = row * 128 + col % 128;
      v[guard + pad + row * 256 + col] =
          Word(i * 197 + (i / 65536) * 997 + salt + (col / 128) * 313);
    }
  return v;
}

struct Storage {
  std::vector<Word> input, expected;
  Buffer<Word> src, dst;
  Tensor x, y;

  Storage(const Context &c, Layout l, std::size_t half, std::size_t pad, Word salt)
      : input(values(l, pad, salt)), expected(guard * 2 + pad + l.elements(), 0xa55a),
        src(c.stream, input), dst(c.stream, expected),
        x(address(src, c.device) + guard + pad + half, l.shape(), bf16, c.device, l.strides()),
        y(address(dst, c.device) + guard + pad, l.shape(), bf16, c.device) {
    for (std::size_t h = 0; h < l.heads; ++h)
      for (std::size_t t = 0; t < l.tokens; ++t)
        for (std::size_t j = 0; j < 128; ++j)
          expected[guard + pad + (h * l.tokens + t) * 128 + j] =
              input[guard + pad + (t * l.heads + h) * 256 + half + j];
  }

  static Word *address(const Buffer<Word> &b, Device device) {
    return static_cast<Word *>(b.view(device, {1}, bf16).data());
  }
  void verify() const {
    src.compare(input);
    dst.compare(expected);
  }
};

void exercise(const Context &first, const Context &second, Layout l, const Policy &policy,
              bool non_blocking) {
  const auto &registry = sdk::global_registry();
  Storage a(first, l, 0, 0, 143), b(second, l, 128, 1, 823);
  auto plan = registry.prepare<Copy>(first, {a.x, a.y}, {non_blocking}, policy);
  require(plan.provider_id() == policy.provider_id, "wrong Copy provider");
  require(!plan.capture_safe(), "unexpected Copy capture capability");
  plan.run(first, {a.x, a.y});
  a.verify();
  plan.run(second, {b.x, b.y});
  b.verify();
  a.verify();

  // Reject even when the logical element count is unchanged.
  auto p = static_cast<Word *>(b.x.data());
  Tensor overlap(p + 1, l.shape(), bf16, second.device);
  Tensor misaligned(reinterpret_cast<char *>(p) + 1, l.shape(), bf16, second.device, l.strides());
  Tensor dense(p, l.shape(), bf16, second.device);
  Tensor repeated(b.y.data(), l.shape(), bf16, second.device, {0, 0, 128, 1});
  const Copy::Attrs attrs{non_blocking};
  require(!plan.run_if_supported(second, {b.x, overlap}, attrs) &&
              !plan.run_if_supported(second, {misaligned, b.y}, attrs) &&
              !plan.run_if_supported(second, {dense, b.y}, attrs) &&
              !plan.run_if_supported(second, {b.x, repeated}, attrs) &&
              !plan.run_if_supported(second, {b.x, b.y}, {!non_blocking}) &&
              !plan.run_if_supported(Context(second.device), {b.x, b.y}, attrs),
          "invalid Copy rebind accepted");
  if (policy.provider_id == half_rows.provider_id) {
    require(!registry.can_prepare<Copy>(second, {dense, b.y}, attrs, policy) &&
                !registry.can_prepare<Copy>(second, {b.x, b.x}, attrs, policy),
            "dense or exact alias routed to half rows");
  }
  // The contract admits an identical strided view as a no-op.
  functional::copy(second, b.x, b.x);
  b.verify();
  std::cout << "PASS " << plan.provider_id() << " H=" << l.heads << " T=" << l.tokens
            << " non_blocking=" << non_blocking << '\n';
}

void check_contexts(const Context &first) {
  const auto &registry = sdk::global_registry();
  Layout l{8, 344};
  Copy::Args views{Tensor(nullptr, l.shape(), bf16, first.device, l.strides()),
                   Tensor(nullptr, l.shape(), bf16, first.device)};
  auto plan = registry.prepare<Copy>(first, views, {}, half_rows);
  Storage a(first, l, 128, 0, 103);
  aclrtContext original = nullptr, other = nullptr;
  require(aclrtGetCurrentContext(&original) == ACL_SUCCESS && original, "missing context");
  require(aclrtCreateContext(&other, static_cast<int>(first.device.index())) == ACL_SUCCESS &&
              other && other != original,
          "create second context");
  Context foreign(first.device);
  require(aclrtCreateStream(&foreign.stream) == ACL_SUCCESS, "create second context stream");
  require(!registry.can_prepare<Copy>(first, views, {}, half_rows),
          "original stream qualified under second context");
  {
    // Use native allocations in the second context. The fixture's RT pool
    // belongs to the original context and must outlive this check.
    const auto bytes = l.elements() * sizeof(Word);
    void *src = nullptr, *dst = nullptr;
    require(aclrtMalloc(&src, 2 * bytes, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS &&
                aclrtMalloc(&dst, bytes, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS,
            "second context allocations");
    auto free_device = [](void *p) { aclrtFree(p); };
    std::unique_ptr<void, decltype(free_device)> x(src, free_device), y(dst, free_device);
    Copy::Args args{Tensor(src, l.shape(), bf16, first.device, l.strides()),
                    Tensor(dst, l.shape(), bf16, first.device)};
    require(aclrtMemset(src, 2 * bytes, 0x53, 2 * bytes) == ACL_SUCCESS &&
                aclrtMemset(dst, bytes, 0xca, bytes) == ACL_SUCCESS,
            "second context initialization");
    auto verify = [&](void *ptr, std::size_t n, Word value) {
      std::vector<Word> data(n);
      const auto length = n * sizeof(Word);
      require(aclrtSynchronizeStream(foreign.stream) == ACL_SUCCESS &&
                  aclrtMemcpy(data.data(), length, ptr, length, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                  data == std::vector<Word>(n, value),
              "second context output mismatch");
    };
    require(!plan.run_if_supported(foreign, args, {}), "plan accepted same-device context change");
    verify(dst, l.elements(), 0xcaca);
    auto local = registry.prepare<Copy>(foreign, args, {}, half_rows);
    local.run(foreign, args);
    verify(dst, l.elements(), 0x5353);
    verify(src, 2 * l.elements(), 0x5353);
  }
  require(aclrtSetCurrentContext(original) == ACL_SUCCESS, "restore original context");
  const bool rejected = !registry.can_prepare<Copy>(foreign, views, {}, half_rows);
  require(aclrtSetCurrentContext(other) == ACL_SUCCESS, "select second context");
  require(aclrtDestroyStream(foreign.stream) == ACL_SUCCESS, "destroy second context stream");
  require(aclrtDestroyContext(other) == ACL_SUCCESS, "destroy second context");
  require(aclrtSetCurrentContext(original) == ACL_SUCCESS, "restore original context");
  require(rejected, "foreign stream qualified under original context");
  plan.run(first, {a.x, a.y});
  a.verify();
  std::cout << "PASS two contexts and cross-stream rejection\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string(argv[2]) == "--variant"),
            "usage: ascend_half_rows_copy device [--variant]");
    const auto device = select_device(std::stoi(argv[1]));
    Stream one, two;
    Context first(device), second(device);
    first.stream = one.value;
    second.stream = two.value;
    const Policy baseline{std::string("pilot.ascend.copy.0:") + Copy::hash};
    for (std::size_t h : {4, 8})
      for (std::size_t t : {128, 256, 257, 316, 344, 505, 511, 512, 513, 1024}) {
        exercise(first, second, {h, t}, baseline, t % 2);
        if (argc == 3)
          exercise(first, second, {h, t}, half_rows, t % 2);
      }
    if (argc == 3) {
      check_contexts(first);
      for (auto l : {Layout{4, 127}, Layout{8, 1025}, Layout{2, 344}}) {
        Storage a(first, l, 0, 0, 199);
        require(!sdk::global_registry().can_prepare<Copy>(first, {a.x, a.y}, {}, half_rows),
                "unsupported geometry accepted");
      }
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
