#ifndef INFINI_OPS_ILUVATAR_CAT_KERNEL_H_
#define INFINI_OPS_ILUVATAR_CAT_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "base/cat.h"
#include "base/copy.h"
#include "native/cuda/iluvatar/ops/copy/kernel.h"

namespace infini::ops {

template <>
class Operator<Cat, Device::Type::kIluvatar> : public Cat {
 public:
  static bool supports(const std::vector<Tensor>& tensors, int64_t dim,
                       Tensor out) {
    return out.device().type() == Device::Type::kIluvatar &&
           Cat::supports(tensors, dim, out);
  }

  Operator(const std::vector<Tensor> tensors, int64_t dim, Tensor out)
      : Cat(tensors, dim, out) {
    if (!supports(tensors, dim, out))
      throw std::invalid_argument(
          "Iluvatar Cat metadata or Copy provider unsupported");

    const auto slices = Slices(tensors, dim_, out);
    copies_.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i)
      copies_.push_back(
          Copy::Make(Config::Automatic(), tensors[i], false, slices[i]));
    capture_safe_ = !copies_.empty();
    for (const auto& copy : copies_) capture_safe_ &= copy->capture_safe();
  }

  bool capture_safe() const override { return capture_safe_; }

  void operator()(const std::vector<Tensor> tensors, int64_t dim,
                  Tensor out) const override {
    const auto slices = Slices(tensors, dim, out);
    for (size_t i = 0; i < tensors.size(); ++i)
      (*copies_[i])(*handle_ptr_, tensors[i], false, slices[i]);
  }

 private:
  static std::vector<Tensor> Slices(const std::vector<Tensor>& tensors,
                                    int64_t dim, Tensor out) {
    std::vector<Tensor> slices;
    slices.reserve(tensors.size());
    size_t offset = 0;
    dim = dim < 0 ? dim + static_cast<int64_t>(out.ndim()) : dim;
    for (const auto& tensor : tensors) {
      void* data = out.data();
      if (tensor.numel())
        data = static_cast<std::byte*>(data) +
               offset * static_cast<size_t>(out.stride(dim)) *
                   out.element_size();
      slices.emplace_back(data, tensor.shape(), out.dtype(), out.device(),
                          out.strides());
      offset += tensor.size(dim);
    }
    return slices;
  }

  std::vector<std::unique_ptr<Operator<Copy>>> copies_;
  bool capture_safe_{false};
};

}  // namespace infini::ops
#endif
