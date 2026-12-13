#ifndef INFINI_OPS_KUNLUN_TRIU_KERNEL_H_
#define INFINI_OPS_KUNLUN_TRIU_KERNEL_H_

#include <cassert>
#include <stdexcept>

#include "base/tril.h"
#include "base/triu.h"
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/runtime_.h"
#include "native/kunlun/triangular_detail.h"

namespace infini::ops {

template <>
class Operator<Triu, Device::Type::kKunlun> : public Triu {
 public:
  using Triu::Triu;

  static bool supports(const Tensor input, const int64_t diagonal, Tensor out) {
    (void)diagonal;
    return detail::KunlunTriangularSupports(input, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const int64_t diagonal,
                  Tensor out) const override {
    detail::KunlunLaunchTriangular(
        true, input, out, diagonal,
        input.ndim() >= 2 ? input.shape()[input.ndim() - 2] : 1,
        stream_ ? stream_ : nullptr);
  }
};

}  // namespace infini::ops

#endif
