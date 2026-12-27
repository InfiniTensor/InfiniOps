#include <infini/ops/contracts/ordered_rms_norm.h>
#include <infini/ops/contracts/ordered_rms_norm_backward.h>
#include <iostream>
#include <limits>

using namespace infini::ops;
using F = contracts::OrderedRmsNorm;
using B = contracts::OrderedRmsNormBackward;

int main() {
  const Device dev(Device::Type::kCambricon, 0);
  const Context c(dev);
  constexpr auto bf = DataType::kBFloat16;
  constexpr auto fp = DataType::kFloat32;
  auto check = [](bool ok) { if (!ok) throw std::runtime_error("ordered RMSNorm domain failed"); };
  for (std::size_t n : {0, 1, 330, 1024, 1025}) {
    for (std::size_t d : {0, 1, 2559, 2560, 2561}) {
      Tensor x(nullptr, {n, d}, bf, dev), w(nullptr, {d}, bf, dev), r(nullptr, {n}, fp, dev);
      // Width and capacity belong to the MLU provider, not v1 validation.
      const bool expected = n > 0 && d > 0;
      check(bool(F::validate(c, {x, x, w, x, x, r}, {}, false)) == expected);
      check(bool(B::validate(c, {x, x, x, w, r, x, x, w}, {}, false)) == expected);
      check(!F::validate(c, {x, x, w, {}, x, r}, {}, false));
      check(!F::validate(c, {x, {}, w, x, x, r}, {}, false));
      check(!F::validate(c, {x, {}, Tensor(nullptr, {d}, fp, dev), {}, x, r}, {}, false));
      check(!B::validate(c, {x, x, x, w, r, x, {}, w}, {}, false));
      check(!B::validate(c, {x, {}, x, w, w, x, {}, {}}, {}, false));
      for (float eps : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()})
        check(!F::validate(c, {x, {}, w, {}, x, r}, {eps}, false));
    }
  }
  alignas(256) unsigned short buf[2560 * 4]{};
  alignas(256) float stat[1]{};
  Tensor x(buf, {1, 2560}, bf, dev), w(buf + 2560, {2560}, bf, dev);
  Tensor r(stat, {1}, fp, dev), y(buf + 5120, {1, 2560}, bf, dev);
  check(bool(F::validate(c, {x, {}, w, {}, y, r}, {}, true)));
  check(!F::validate(c, {x, {}, w, {}, x, r}, {}, true));
  check(!F::validate(c, {x, x, w, y, y, r}, {}, true));
  check(!B::validate(c, {x, {}, x, w, r, y, y, {}}, {}, true));
  check(!B::validate(c, {x, {}, x, w, r, y, {}, w}, {}, true));
  // Read strides and large but valid shapes do not depend on the backend.
  const Device cpu(Device::Type::kCpu, 0);
  const Context host(cpu);
  Tensor a(nullptr, {1025, 7}, bf, cpu, {11, 1}), wt(nullptr, {7}, bf, cpu);
  Tensor inv(nullptr, {1025}, fp, cpu);
  check(bool(F::validate(host, {a, {}, wt, {}, a, inv}, {}, false)));
  check(bool(B::validate(host, {a, {}, a, wt, inv, a, a, {}}, {}, false)));
  check(!F::validate(host, {a, {}, wt, {}, a, inv}, {}, true));
  check(!F::validate(c, {a, {}, wt, {}, a, inv}, {}, false));
  Tensor repeated(nullptr, {1025, 7}, bf, cpu, {0, 1});
  check(!F::validate(host, {a, {}, wt, {}, repeated, inv}, {}, false));
  constexpr auto huge = std::numeric_limits<std::ptrdiff_t>::max();
  Tensor wide(nullptr, {1025, 7}, bf, cpu, {huge, 1});
  check(!B::validate(host, {wide, {}, a, wt, inv, a, {}, {}}, {}, false));
  Tensor overflow(reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - 1),
                  {1, 2560}, bf, dev);
  check(!F::validate(c, {x, {}, w, {}, overflow, r}, {}, true));
  Tensor partial(buf + 1, {1, 2560}, bf, dev);
  check(!F::validate(c, {x, {}, w, {}, partial, r}, {}, true));
  Tensor unaligned(reinterpret_cast<char *>(buf) + 1, {1, 2560}, bf, dev);
  check(!B::validate(c, {unaligned, {}, x, w, r, y, {}, {}}, {}, true));
  std::cout << "ordered RMSNorm metadata passed\n";
}
