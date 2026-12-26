#pragma once
#include "device.h"
#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include <cnnl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

namespace ln_test {
using namespace infini::ops;
using namespace cambricon_test;
using F = contracts::LayerNormTraining;
using B = contracts::LayerNormBackward;
using Word = std::uint16_t;
using Shape = Tensor::Shape;
const Policy cnnl{"cambricon.cnnl.layer_norm_training.two_pass"};
const Policy bang{std::string("cambricon.bang.layer_norm_training:") + F::hash};
const Device dev(Device::Type::kCambricon, 0);
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32;

inline void identify() {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "missing PCI identity");
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", static_cast<unsigned char>(prop.uuid.uuid[i]));
  const char *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "unexpected UUID");
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  std::cout << "pid=" << getpid() << " visible=1 logical=0 device=" << prop.name
            << " uuid=" << uuid << " pci=" << std::getenv("INFINIOPS_TEST_CAMBRICON_PCI")
            << " CNNL=" << major << "." << minor << "." << patch << std::endl;
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  if (const char *file = std::getenv("LN_TEST_PID_CONFIRMED")) {
    Buffer live(4096);
    for (int i = 0; i < 150 && access(file, F_OK); ++i) usleep(100000);
    require(!access(file, F_OK), "missing external PID confirmation");
  }
}

inline float decode(Word w) {
  std::uint32_t bits = std::uint32_t(w) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}
inline Word rounded(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

struct Data {
  std::size_t rows, width, n;
  Buffer x, weight, bias, y, mean, inv, dy, dx, dw, db;

  Data(std::size_t r, std::size_t w)
      : rows(r), width(w), n(r * w), x((n + 2) * 2), weight((w + 2) * 2),
        bias(weight.bytes), y(x.bytes), mean((r + 2) * 4), inv(mean.bytes),
        dy(x.bytes), dx(x.bytes), dw(weight.bytes), db(weight.bytes) {}

  F::Args forward(int offset, std::size_t batch = 1) {
    Shape shape = batch ? Shape{batch, rows / batch, width} : Shape{rows, width};
    Shape stats = batch ? Shape{batch, rows / batch, 1} : Shape{rows, 1};
    auto tensor = [offset](Buffer &b, const Shape &s) {
      return Tensor(static_cast<Word *>(b.data) + offset, s, bf, dev);
    };
    return {tensor(x, shape), tensor(weight, {width}), tensor(bias, {width}), tensor(y, shape),
            Tensor(static_cast<float *>(mean.data) + offset, stats, fp, dev),
            Tensor(static_cast<float *>(inv.data) + offset, stats, fp, dev)};
  }

  B::Args backward(const F::Args &a, int offset) {
    auto tensor = [offset](Buffer &b, const auto &s) {
      return Tensor(static_cast<Word *>(b.data) + offset, s, bf, dev);
    };
    return {tensor(dy, a.input.shape()), a.input, a.mean, a.rstd, a.weight,
            tensor(dx, a.input.shape()), tensor(dw, Shape{width}), tensor(db, Shape{width})};
  }
};

inline Context context(Queue &queue) {
  Context ctx(dev);
  ctx.stream = queue.value;
  return ctx;
}
inline void workspace(Context &ctx, Buffer &b) {
  ctx.workspace = b.data;
  ctx.workspace_size_in_bytes = b.bytes;
}
} // namespace ln_test
