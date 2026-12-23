#ifndef INFINI_OPS_BASE_GELU_TANH_AND_MUL_H_
#define INFINI_OPS_BASE_GELU_TANH_AND_MUL_H_

#include <cassert>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Aligned with vLLM `vllm._custom_ops.gelu_tanh_and_mul` / `GeluAndMul`:
// Overload 1 (fused gate+up): `input` [..., 2*D] -> `out = gelu_tanh(input[...,
// :D]) * input[..., D:]` [..., D]. Overload 2 (separate gate, up): `gate` [...,
// D], `up` [..., D] -> `out = gelu_tanh(gate) * up` [..., D].
class GeluTanhAndMul : public Operator<GeluTanhAndMul> {
 public:
  GeluTanhAndMul(const Tensor input, Tensor out)
      : ndim_{out.ndim()},
        output_size_{out.numel()},
        input_type_{input.dtype()},
        out_type_{out.dtype()},
        input_shape_{input.shape()},
        out_shape_{out.shape()},
        input_strides_{input.strides()},
        out_strides_{out.strides()},
        hidden_size_{out.size(-1)},
        is_input_contiguous_{input.IsContiguous()},
        is_up_contiguous_{true},
        is_out_contiguous_{out.IsContiguous()},
        is_binary_{false} {
    assert(input.ndim() == out.ndim() &&
           "`GeluTanhAndMul` requires input and output ranks to match");
    assert(input_type_ == out_type_ &&
           "`GeluTanhAndMul` requires input and output dtypes to match");
    assert(
        input.size(-1) == 2 * hidden_size_ &&
        "`GeluTanhAndMul` requires input last dim to be twice output last dim");
    for (Tensor::Size i = 0; i + 1 < ndim_; ++i) {
      assert(input.size(i) == out.size(i) &&
             "`GeluTanhAndMul` requires matching leading dimensions");
    }
  }

  GeluTanhAndMul(const Tensor gate, const Tensor up, Tensor out)
      : ndim_{out.ndim()},
        output_size_{out.numel()},
        input_type_{gate.dtype()},
        out_type_{out.dtype()},
        input_shape_{gate.shape()},
        out_shape_{out.shape()},
        input_strides_{gate.strides()},
        out_strides_{out.strides()},
        hidden_size_{out.size(-1)},
        is_input_contiguous_{gate.IsContiguous()},
        is_up_contiguous_{up.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()},
        is_binary_{true} {
    assert(gate.shape() == up.shape() && gate.shape() == out.shape() &&
           "`GeluTanhAndMul` binary overload requires matching shapes");
    assert(gate.dtype() == up.dtype() && gate.dtype() == out.dtype() &&
           "`GeluTanhAndMul` binary overload requires matching dtypes");
  }

  virtual void operator()(const Tensor input, Tensor out) const = 0;
  virtual void operator()(const Tensor gate, const Tensor up,
                          Tensor out) const = 0;

  template <typename TensorLike>
  static auto MakeReturnValue(const TensorLike& input) {
    typename TensorLike::Shape out_shape{input.shape()};
    assert(!out_shape.empty() && out_shape.back() % 2 == 0 &&
           "`GeluTanhAndMul` requires an even input last dimension");
    out_shape.back() /= 2;
    return TensorLike::Empty(out_shape, input.dtype(), input.device());
  }

  template <typename TensorLike>
  static auto MakeReturnValue(const TensorLike& gate, const TensorLike&) {
    return TensorLike::Empty(gate.shape(), gate.dtype(), gate.device());
  }

 protected:
  Tensor::Size ndim_{0};
  Tensor::Size output_size_{0};
  DataType input_type_;
  DataType out_type_;
  Tensor::Shape input_shape_;
  Tensor::Shape out_shape_;
  Tensor::Strides input_strides_;
  Tensor::Strides out_strides_;
  Tensor::Size hidden_size_{0};
  bool is_input_contiguous_{false};
  bool is_up_contiguous_{false};
  bool is_out_contiguous_{false};
  bool is_binary_{false};
};

}  // namespace infini::ops

#endif
