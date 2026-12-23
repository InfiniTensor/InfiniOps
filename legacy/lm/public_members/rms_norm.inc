  // From InfiniOps 4d32ac4, src/base/rms_norm.h
  static bool Valid(const Tensor input, const Tensor weight, const Tensor out) {
    return input.ndim() != 0 && input.shape() == out.shape() &&
           input.size(-1) != 0 && weight.ndim() == 1 &&
           weight.size(0) == input.size(-1) && input.dtype() == out.dtype() &&
           input.device() == out.device() && input.device() == weight.device();
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor out) {
    // The frozen object stores only a batch, a head count and a row width.
    // Valid describes the math. Construction also needs a representable rank.
    return (input.ndim() == 2 || input.ndim() == 3) && Valid(input, weight, out);
  }

  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor out) {
    return supports(input, weight, out);
  }
