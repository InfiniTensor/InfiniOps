#include <infini/ops/compat/generated.h>

#include "../../../providers/cpu/aten/add/submission.h"
#include "../../../providers/cpu/aten/cat/submission.h"
#include "../../../providers/cpu/aten/convolution/submission.h"
#include "../../../providers/cpu/aten/gelu/submission.h"
#include "../../../providers/cpu/aten/mul/submission.h"
#include "../../../providers/cpu/aten/relu/submission.h"
#include "../../../providers/cpu/aten/sigmoid/submission.h"
#include "../../../providers/cpu/aten/silu/submission.h"
#include "../../../providers/cpu/aten/softmax/submission.h"

namespace infini::ops {
namespace {
class CpuAtenAdd final : public Add {
public:
  using Add::Add;

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    const Tensor lhs(input.data(), input_shape_, input_type_, input.device(), input_strides_);
    const Tensor rhs(other.data(), other_shape_, other_type_, other.device(), other_strides_);
    const Tensor result(out.data(), out_shape_, out_type_, out.device(), out_strides_);
    cpu::aten::submit_add(lhs, rhs, alpha, result);
  }

  void operator()(Tensor input, Tensor other, Tensor out) const {
    (*this)(std::move(input), std::move(other), 1.0, std::move(out));
  }
};

class CpuAtenCat final : public Cat {
public:
  using Cat::Cat;

  void operator()(std::vector<Tensor> tensors, int64_t dim, Tensor out) const override {
    cpu::aten::submit_cat(tensors, dim, out);
  }
};

class CpuAtenConvolution final : public Convolution {
public:
  using Convolution::Convolution;

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  std::vector<int64_t> stride, std::vector<int64_t> padding,
                  std::vector<int64_t> dilation, bool transposed,
                  std::vector<int64_t> output_padding, int64_t groups, Tensor out) const override {
    cpu::aten::submit_convolution(input, weight, bias, stride, padding, dilation, transposed,
                                output_padding, groups, out);
  }
};

class CpuAtenGelu final : public Gelu {
public:
  using Gelu::Gelu;

  void operator()(Tensor input, std::string approximate, Tensor out) const override {
    cpu::aten::submit_gelu(input, approximate, out);
  }
};

class CpuAtenMul final : public Mul {
public:
  using Mul::Mul;

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    cpu::aten::submit_mul(input, other, out);
  }
};

class CpuAtenRelu final : public Relu {
public:
  using Relu::Relu;

  void operator()(Tensor input, Tensor out) const override {
    cpu::aten::submit_relu(input, out);
  }
};

class CpuAtenSigmoid final : public Sigmoid {
public:
  using Sigmoid::Sigmoid;

  void operator()(Tensor input, Tensor out) const override {
    cpu::aten::submit_sigmoid(input, out);
  }
};

class CpuAtenSilu final : public Silu {
public:
  using Silu::Silu;

  void operator()(Tensor input, Tensor out) const override {
    cpu::aten::submit_silu(input, out);
  }
};

class CpuAtenSoftmax final : public Softmax {
public:
  using Softmax::Softmax;

  void operator()(Tensor input, int64_t dim, std::optional<DataType> dtype, Tensor out) const override {
    cpu::aten::submit_softmax(input, dim, dtype, out);
  }
};

inline constexpr char add[] = "cpu.aten.add";
inline constexpr char cat[] = "cpu.aten.cat";
inline constexpr char convolution[] = "cpu.aten.convolution";
inline constexpr char gelu[] = "cpu.aten.gelu";
inline constexpr char mul[] = "cpu.aten.mul";
inline constexpr char relu[] = "cpu.aten.relu";
inline constexpr char sigmoid[] = "cpu.aten.sigmoid";
inline constexpr char silu[] = "cpu.aten.silu";
inline constexpr char softmax[] = "cpu.aten.softmax";

template <const char *Id, class Op, class Adapter, std::size_t Slot = 8>
using CpuOperator =
    compat::fixed_import::PinnedOperator<Id, Op, Adapter, Device::Type::kCpu, Slot>;
using CpuAten = compat::fixed_import::PinnedGroup<
    CpuOperator<add, Add, CpuAtenAdd, 1>, CpuOperator<cat, Cat, CpuAtenCat>,
    CpuOperator<convolution, Convolution, CpuAtenConvolution>,
    CpuOperator<gelu, Gelu, CpuAtenGelu>, CpuOperator<mul, Mul, CpuAtenMul>,
    CpuOperator<relu, Relu, CpuAtenRelu>, CpuOperator<sigmoid, Sigmoid, CpuAtenSigmoid>,
    CpuOperator<silu, Silu, CpuAtenSilu>, CpuOperator<softmax, Softmax, CpuAtenSoftmax>>;
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_cpu_native_mul(Registry &);
INFINIOPS_INTERNAL void register_lm_native_cpu_add_0(Registry &);
INFINIOPS_INTERNAL void register_lm_native_cpu_cat_0(Registry &);
INFINIOPS_INTERNAL void register_lm_native_cpu_relu_0(Registry &);
INFINIOPS_INTERNAL void register_lm_native_cpu_rms_norm_0(Registry &);
INFINIOPS_INTERNAL void register_lm_native_cpu_silu_0(Registry &);

INFINIOPS_INTERNAL void register_infinitensor_cpu_shared(Registry &registry) {
  register_lm_native_cpu_add_0(registry);
  register_lm_native_cpu_cat_0(registry);
  register_lm_native_cpu_relu_0(registry);
  register_lm_native_cpu_rms_norm_0(registry);
  register_lm_native_cpu_silu_0(registry);
  register_infinitensor_cpu_native_mul(registry);
#ifdef INFINIOPS_FIXED_CPU_ATEN_ROUTES
  compat::fixed_import::Assembly<CpuAten>::attach(registry);
#else
  CpuAten::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops
