// Regression for the MLU590-M9D / CNNL 2.2.14 direct SiLU backward path.
// Use a next SDK with cambricon/cnnl/pointwise_ops.
#include "device.h"
#include <infini/ops/contracts/silu_backward.h>
#include <cnnl.h>

#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <type_traits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::SiluBackward;
const Device device(Device::Type::kCambricon, 0);

void success(cnnlStatus_t status) {
  require(status == CNNL_STATUS_SUCCESS, "CNNL reference failed");
}

template <class T, auto Create, auto Destroy> auto make_descriptor() {
  T value = nullptr;
  success(Create(&value));
  return std::unique_ptr<std::remove_pointer_t<T>, decltype(Destroy)>(value, Destroy);
}

// Compute in FP32 even for BF16, with one final cast. Comparing raw words
// also checks NaN encodings, subnormal gradients and the sign of zero.
template <class Word>
void reference(cnrtQueue_t queue, Word *dy, Word *x, Word *dx, int count) {
  auto h = make_descriptor<cnnlHandle_t, cnnlCreate, cnnlDestroy>();
  success(cnnlSetQueue(h.get(), queue));
  auto activation = make_descriptor<cnnlActivationDescriptor_t, cnnlCreateActivationDescriptor,
                                    cnnlDestroyActivationDescriptor>();
  auto mode = CNNL_ACTIVATION_SILU;
  auto precision = CNNL_ACTIVATION_HIGH_PRECISION;
  success(cnnlSetActivationDescAttr(activation.get(), CNNL_ACTIVATION_MODE, &mode, sizeof(mode)));
  success(cnnlSetActivationDescAttr(activation.get(), CNNL_ACTIVATION_PREFERENCE,
                                    &precision, sizeof(precision)));
  auto tensor = [&](cnnlDataType_t type) {
    auto desc = make_descriptor<cnnlTensorDescriptor_t, cnnlCreateTensorDescriptor,
                                cnnlDestroyTensorDescriptor>();
    success(cnnlSetTensorDescriptor(desc.get(), CNNL_LAYOUT_ARRAY, type, 1, &count));
    return desc;
  };
  auto fp = tensor(CNNL_DTYPE_FLOAT);
  auto backward = [&](void *g, void *input, void *out) {
    success(cnnlActivationBackward(h.get(), activation.get(), nullptr, nullptr, nullptr,
                                   fp.get(), g, fp.get(), input, nullptr, fp.get(), out));
  };
  if constexpr (sizeof(Word) == 2) {
    auto bf = tensor(CNNL_DTYPE_BFLOAT16);
    Buffer a(count * sizeof(float)), b(a.bytes), c(a.bytes);
    success(cnnlCastDataType(h.get(), bf.get(), x, CNNL_CAST_BFLOAT16_TO_FLOAT, fp.get(), a.data));
    success(cnnlCastDataType(h.get(), bf.get(), dy, CNNL_CAST_BFLOAT16_TO_FLOAT, fp.get(), b.data));
    backward(b.data, a.data, c.data);
    success(cnnlCastDataType(h.get(), fp.get(), c.data, CNNL_CAST_FLOAT_TO_BFLOAT16, bf.get(), dx));
    check(cnrtQueueSync(queue));
  } else {
    backward(dy, x, dx);
    check(cnrtQueueSync(queue));
  }
}

template <class Word> void exercise(std::size_t rows, std::size_t cols) {
  constexpr bool bf = sizeof(Word) == 2;
  constexpr auto dtype = bf ? DataType::kBFloat16 : DataType::kFloat32;
  const std::size_t n = rows * cols;
  std::vector<Word> x(n + 128), dy(x.size()), guard(x.size(), 0x5123);
  Buffer input(x.size() * sizeof(Word)), grad(input.bytes), out(input.bytes), ref(input.bytes);
  const auto &registry = sdk::global_registry();
  const Tensor::Shape shape{1, rows, cols};
  auto view = [&](Buffer &b, int offset) {
    return Tensor(static_cast<Word *>(b.data) + offset, shape, dtype, device);
  };
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  auto plan = registry.prepare<Op>(ctx, {view(grad, 64), view(input, 64), view(out, 64)}, {});
  require(plan.provider_id() == std::string("cambricon.cnnl.silu_backward:") + Op::hash,
          "wrong provider");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");

  std::mt19937 rng(123);
  for (int offset : {64, 1, 3}) {
    auto queue = offset == 64 ? first.value : second.value;
    ctx.stream = queue;
    const bool shared = offset == 3;
    for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] = bf ? Word(i) : Word(rng());
      dy[i] = Word(rng());
    }
    if (n && !shared) {
      // x=1, dy=2*min_subnormal in FP32. Multiplying dy by sigmoid
      // first yields 1 unit instead of 2. At -89, exp(89) overflows.
      x[offset] = bf ? 0 : 0x3f800000u;
      dy[offset] = 2;
      x[offset + 1] = bf ? 0xc2b2u : 0xc2b20000u;
      dy[offset + 1] = bf ? 0x7180u : 0x71800000u;
      x[offset + 2] = bf ? 0xc2b1u : 0xc2b10000u;
      dy[offset + 2] = dy[offset + 1];
      // BF16 x=-47.75, dy=2^-64. Multiplying dy into sigmoid before
      // applying the remaining factor gives 0x8033 instead of 0x8032.
      x[offset + 3] = bf ? 0xc23fu : 0xbfe49564u;
      dy[offset + 3] = bf ? 0x1f80u : 0x402db87eu;
      const std::uint32_t special[] = {0, 0x80000000u, 0x7f800000u, 0xff800000u,
                                       0x7fc10000u, 0x7f810000u, 0x00800000u, 0x7f7f0000u};
      int j = offset + 4;
      for (auto value : special) {
        x[j] = Word(value >> (bf ? 16 : 0));
        dy[j++] = bf ? 0x3f80u : 0x3f800000u;
      }
    }
    input.put(x);
    grad.put(dy);
    out.put(guard);
    ref.put(guard);
    auto &source = shared ? input : grad;
    auto g = view(source, offset), a = view(input, offset), y = view(out, offset);
    if (n) {
      require(!registry.can_prepare<Op>(ctx, {g, a, a}, {}) &&
                  !registry.can_prepare<Op>(ctx, {g, a, g}, {}) &&
                  !registry.can_prepare<Op>(ctx, {g, a, view(input, offset + 1)}, {}),
              "accepted overlapping output");
      reference(queue, static_cast<Word *>(source.data) + offset,
                static_cast<Word *>(input.data) + offset, static_cast<Word *>(ref.data) + offset, n);
    }
    plan.run(ctx, {g, a, y});
    check(cnrtQueueSync(queue));
    const auto actual = out.get<Word>();
    require(actual == ref.get<Word>(), "gradient or padding mismatch");
    require(input.get<Word>() == x && grad.get<Word>() == dy, "input modified");
    if (n && !shared) {
      require(actual[offset + 3] == (bf ? 0x8032u : 0xbe53483cu), "multiplication order changed");
      require(actual[offset] == (bf ? 1u : 2u), "subnormal rounding changed");
      require(actual[offset + 1] == (bf ? 0x8000u : 0x80000000u), "lost negative zero");
      require(actual[offset + 2] == (bf ? 0xb4dbu : 0xb4daaee4u), "near-overflow result changed");
    }
  }
  std::cout << (bf ? "BF16 " : "FP32 ") << rows << " x " << cols << " passed" << std::endl;
}
} // namespace

int main() {
  use_isolated_card();
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  require(major == 2 && minor == 2 && patch == 14 && !std::strcmp(prop.name, "MLU590-M9D"),
          "requires CNNL 2.2.14 on MLU590-M9D");
  for (auto cols : {0, 4096, 4097, 65537}) {
    exercise<std::uint16_t>(1, cols);
    exercise<std::uint32_t>(1, cols);
  }
  for (auto cols : {4096, 12288}) {
    exercise<std::uint16_t>(330, cols);
    exercise<std::uint32_t>(330, cols);
  }
}
