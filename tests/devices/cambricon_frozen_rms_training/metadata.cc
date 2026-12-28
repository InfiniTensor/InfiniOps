#include <infini/ops/contracts/frozen_rms_norm.h>
#include <infini/ops/contracts/frozen_rms_norm_backward.h>
#include <iostream>
#include <limits>

using namespace infini::ops;
using F = contracts::FrozenRmsNorm;
using B = contracts::FrozenRmsNormBackward;

int main() {
  const Device dev(Device::Type::kCpu, 0);
  const Context c(dev);
  constexpr auto bf = DataType::kBFloat16;
  constexpr auto fp = DataType::kFloat32;
  const auto &reg = sdk::global_registry();
  auto check = [](bool ok) { if (!ok) throw std::runtime_error("frozen RMSNorm metadata failure"); };
  for (std::size_t n : {0, 1, 31, 32, 33, 65536, 65537}) {
    for (std::size_t d : {0, 1, 128, 256, 4096}) {
      Tensor x(nullptr, {n, d}, bf, dev), w(nullptr, {d}, bf, dev), r(nullptr, {n}, fp, dev);
      const bool expected = n && d;
      // Tile sizes and row bounds are provider-specific.
      check(bool(F::validate(c, {x, w, x, r}, {}, false)) == expected);
      check(bool(B::validate(c, {x, x, w, r, x}, {}, false)) == expected);
      check(!F::validate(c, {x, w, x, r}, {}, true));
      check(!B::validate(c, {x, x, w, r, x}, {}, true));
      check(!F::validate(c, {x, Tensor(nullptr, {d}, fp, dev), x, r}, {}, false));
      check(!F::validate(c, {x, w, x, Tensor(nullptr, {n, 1}, fp, dev)}, {}, false));
      check(!B::validate(c, {x, x, w, Tensor(nullptr, {n}, bf, dev), x}, {}, false));
      check(!B::validate(c, {Tensor(nullptr, {n, d + 1}, bf, dev), x, w, r, x}, {}, false));
      check(!B::validate(c, {x, x, Tensor(nullptr, {d + 1}, bf, dev), r, x}, {}, false));
      for (float eps : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()})
        check(!F::validate(c, {x, w, x, r}, {eps}, false));
      check(!reg.can_prepare<F>(c, {x, w, x, r}, {}));
      check(!reg.can_prepare<B>(c, {x, x, w, r, x}, {}));
    }
  }
  alignas(256) unsigned short buf[1024]{};
  alignas(256) float stats[2]{};
  Tensor x(buf, {2, 128}, bf, dev), w(buf + 256, {128}, bf, dev);
  Tensor r(stats, {2}, fp, dev), y(buf + 512, {2, 128}, bf, dev);
  check(bool(F::validate(c, {x, w, y, r}, {}, true)));
  check(bool(B::validate(c, {x, x, w, r, y}, {}, true)));
  check(!F::validate(c, {x, w, y, Tensor(buf + 512, {2}, fp, dev)}, {}, true));
  check(!F::validate(c, {x, w, Tensor(buf + 128, {2, 128}, bf, dev), r}, {}, true));
  check(!B::validate(c, {y, x, w, r, y}, {}, true));
  check(!B::validate(c, {x, x, w, r, Tensor(buf + 512, {2, 128}, bf, dev, {0, 1})}, {}, true));
  check(!B::validate(c, {x, x, w, Tensor(stats, {2}, fp, Device(Device::Type::kCpu, 1)), y}, {}, true));
  Tensor unaligned(reinterpret_cast<char *>(buf) + 1, {2, 128}, bf, dev);
  check(!B::validate(c, {unaligned, x, w, r, y}, {}, true));
  Tensor overflow(reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - 1),
                  {2, 128}, bf, dev);
  check(!F::validate(c, {x, w, overflow, r}, {}, true));
  std::cout << "frozen RMSNorm metadata passed\n";
}
