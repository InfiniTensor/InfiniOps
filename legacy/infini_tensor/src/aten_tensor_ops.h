#pragma once

#include <infini/ops/compat/generated.h>

namespace infini::ops::compat {
template <class Submission> class LegacyAtenAvgPool2d final : public AvgPool2d {
public:
  using AvgPool2d::AvgPool2d;

  void operator()(Tensor input, std::vector<std::int64_t> kernel,
                  std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                  bool ceil_mode, bool count_include_pad,
                  std::optional<std::int64_t> divisor, Tensor out) const override {
    Submission::submit_avg_pool2d(execution_context(out.device()), input, kernel, stride, padding,
                                 ceil_mode, count_include_pad, divisor, out);
  }
};

template <class Submission> class LegacyAtenClip final : public Clip {
public:
  using Clip::Clip;

  void operator()(Tensor input, std::optional<double> min, std::optional<double> max,
                  Tensor out) const override {
    Submission::submit_clip(execution_context(out.device()), input, min, max, out);
  }

  void operator()(Tensor input, std::optional<Tensor> min, std::optional<Tensor> max,
                  Tensor out) const override {
    Submission::submit_clip(execution_context(out.device()), input, min, max, out);
  }
};

template <class Submission> class LegacyAtenConvolution final : public Convolution {
public:
  using Convolution::Convolution;

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                  std::vector<std::int64_t> dilation, bool transposed,
                  std::vector<std::int64_t> output_padding, std::int64_t groups,
                  Tensor out) const override {
    Submission::submit_convolution(execution_context(out.device()), input, weight, bias,
                                        stride, padding, dilation, transposed, output_padding,
                                        groups, out);
  }
};

template <class Submission> class LegacyAtenExpandCopy final : public ExpandCopy {
public:
  using ExpandCopy::ExpandCopy;

  void operator()(Tensor input, std::vector<int64_t> size, bool implicit, Tensor out) const override {
    Submission::submit_expand_copy(execution_context(out.device()), input, size, implicit, out);
  }
};

template <class Submission> class LegacyAtenMean final : public Mean {
public:
  using Mean::Mean;

  void operator()(Tensor input, std::optional<std::vector<int64_t>> dim, bool keepdim,
                  std::optional<DataType> dtype, Tensor out) const override {
    Submission::submit_mean(execution_context(out.device()), input, dim, keepdim, dtype, out);
  }

  void operator()(Tensor input, std::optional<DataType> dtype, Tensor out) const override {
    Submission::submit_mean(execution_context(out.device()), input, dtype, out);
  }
};

template <class Submission> class LegacyAtenPermuteCopy final : public PermuteCopy {
public:
  using PermuteCopy::PermuteCopy;

  void operator()(Tensor input, std::vector<int64_t> dims, Tensor out) const override {
    Submission::submit_permute_copy(execution_context(out.device()), input, dims, out);
  }
};

template <class Submission> class LegacyAtenSliceCopy final : public SliceCopy {
public:
  using SliceCopy::SliceCopy;

  void operator()(Tensor input, int64_t dim, std::optional<int64_t> start,
                  std::optional<int64_t> end, int64_t step, Tensor out) const override {
    Submission::submit_slice_copy(execution_context(out.device()), input, dim, start, end, step, out);
  }
};

template <class Submission> class LegacyAtenSoftmax final : public Softmax {
public:
  using Softmax::Softmax;

  void operator()(Tensor input, std::int64_t dim, std::optional<DataType> dtype,
                  Tensor out) const override {
    Submission::submit_softmax(execution_context(out.device()), input, dim, dtype, out);
  }
};
} // namespace infini::ops::compat
