#pragma once

#include <nvidia/cuda/copy/shared_metadata.h>

namespace infini::ops::nvidia::copy_metadata {

// The frozen Tensor wrapper always uploads. The original LM wrapper skips
// empty/linear copies, and the shared LM adapter already completes its upload.
enum class Upload { Always, Strided, AlreadyPublished };

template <class Base, Upload Policy> class GuardedCopy final : public Base {
public:
  GuardedCopy(const Tensor input, bool non_blocking, Tensor out)
      : GuardedCopy(Owner::for_device(input.device().index()), input, non_blocking, out) {}

  void operator()(const Tensor input, bool non_blocking, Tensor out) const override {
    owner_.validate(static_cast<CUstream>(this->stream_));
    Base::operator()(input, non_blocking, out);
  }

private:
  GuardedCopy(Owner owner, const Tensor input, bool non_blocking, Tensor out)
      : Base(input, non_blocking, out), owner_(owner) {
    if constexpr (Policy == Upload::Always)
      Completion<EventApi>{}.finish();
    if constexpr (Policy == Upload::Strided) {
      if (this->output_size_ && !(this->is_input_contiguous_ && this->is_out_contiguous_))
        Completion<EventApi>{}.finish();
    }
  }

  const Owner owner_;
};
} // namespace infini::ops::nvidia::copy_metadata
