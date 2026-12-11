#include <infini/ops/compat/generated.h>

#include "../../../providers/cpu/aten/avg_pool2d/submission.h"
#include "../../../providers/cpu/aten/clip/submission.h"
#include "../../../providers/cpu/aten/expand_copy/submission.h"
#include "../../../providers/cpu/aten/hardsigmoid/submission.h"
#include "../../../providers/cpu/aten/matmul/submission.h"
#include "../../../providers/cpu/aten/mean/submission.h"
#include "../../../providers/cpu/aten/permute_copy/submission.h"
#include "../../../providers/cpu/aten/slice_copy/submission.h"
#include "../../../providers/cpu/aten/max_pool2d_with_indices/submission.h"
#include "../../../providers/cpu/aten/native_batch_norm/submission.h"

namespace infini::ops {
namespace {
class CpuAtenAvgPool2d final : public AvgPool2d {
public:
  using AvgPool2d::AvgPool2d;

  void operator()(Tensor input, std::vector<std::int64_t> kernel,
                  std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                  bool ceil_mode, bool count_include_pad,
                  std::optional<std::int64_t> divisor, Tensor out) const override {
    cpu::aten::submit_avg_pool2d(std::move(input), kernel, stride, padding,
                                 ceil_mode, count_include_pad, divisor, std::move(out));
  }
};

class CpuAtenMaxPool2dWithIndices final : public MaxPool2dWithIndices {
public:
  using MaxPool2dWithIndices::MaxPool2dWithIndices;

  void operator()(Tensor input, std::vector<std::int64_t> kernel,
                  std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                  std::vector<std::int64_t> dilation, bool ceil_mode,
                  Tensor out, Tensor indices) const override {
    cpu::aten::submit_max_pool2d_with_indices(input, kernel, stride, padding,
                                             dilation, ceil_mode, out, indices);
  }
};

class CpuAtenNativeBatchNorm final : public NativeBatchNorm {
public:
  using NativeBatchNorm::NativeBatchNorm;

  void operator()(Tensor input, std::optional<Tensor> weight,
                  std::optional<Tensor> bias, std::optional<Tensor> running_mean,
                  std::optional<Tensor> running_var, bool training, double momentum,
                  double eps, Tensor out, Tensor save_mean, Tensor save_invstd) const override {
    cpu::aten::submit_native_batch_norm(input, weight, bias, running_mean, running_var,
                                       training, momentum, eps, out, save_mean, save_invstd);
  }
};

class CpuAtenClip final : public Clip {
public:
  using Clip::Clip;

  void operator()(Tensor input, std::optional<double> min, std::optional<double> max,
                  Tensor out) const override {
    cpu::aten::submit_clip(input, min, max, out);
  }

  void operator()(Tensor input, std::optional<Tensor> min, std::optional<Tensor> max,
                  Tensor out) const override {
    cpu::aten::submit_clip(input, min, max, out);
  }
};

class CpuAtenExpandCopy final : public ExpandCopy {
public:
  using ExpandCopy::ExpandCopy;

  void operator()(Tensor input, std::vector<int64_t> size, bool implicit, Tensor out) const override {
    cpu::aten::submit_expand_copy(input, size, implicit, out);
  }
};

class CpuAtenHardsigmoid final : public Hardsigmoid {
public:
  using Hardsigmoid::Hardsigmoid;

  void operator()(Tensor input, Tensor out) const override {
    cpu::aten::submit_hardsigmoid(input, out);
  }
};

class CpuAtenMatmul final : public Matmul {
public:
  using Matmul::Matmul;

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    cpu::aten::submit_matmul(input, other, out);
  }
};

class CpuAtenMean final : public Mean {
public:
  using Mean::Mean;

  void operator()(Tensor input, std::optional<std::vector<int64_t>> dim, bool keepdim,
                  std::optional<DataType> dtype, Tensor out) const override {
    cpu::aten::submit_mean(input, dim, keepdim, dtype, out);
  }

  void operator()(Tensor input, std::optional<DataType> dtype, Tensor out) const override {
    cpu::aten::submit_mean(input, dtype, out);
  }
};

class CpuAtenPermuteCopy final : public PermuteCopy {
public:
  using PermuteCopy::PermuteCopy;

  void operator()(Tensor input, std::vector<int64_t> dims, Tensor out) const override {
    cpu::aten::submit_permute_copy(input, dims, out);
  }
};

class CpuAtenSliceCopy final : public SliceCopy {
public:
  using SliceCopy::SliceCopy;

  void operator()(Tensor input, int64_t dim, std::optional<int64_t> start,
                  std::optional<int64_t> end, int64_t step, Tensor out) const override {
    cpu::aten::submit_slice_copy(input, dim, start, end, step, out);
  }
};

inline constexpr char avg_pool[] = "cpu.aten.avg_pool2d";
inline constexpr char clip[] = "cpu.aten.clip";
inline constexpr char expand_copy[] = "cpu.aten.expand_copy";
inline constexpr char hardsigmoid[] = "cpu.aten.hardsigmoid";
inline constexpr char matmul[] = "cpu.aten.matmul";
inline constexpr char mean[] = "cpu.aten.mean";
inline constexpr char permute_copy[] = "cpu.aten.permute_copy";
inline constexpr char slice_copy[] = "cpu.aten.slice_copy";
inline constexpr char max_pool[] = "cpu.aten.max_pool2d_with_indices";
inline constexpr char batch_norm[] = "cpu.aten.native_batch_norm";

template <const char *Id, class Op, class Adapter>
using CpuOperator = compat::fixed_import::PinnedOperator<
    Id, Op, Adapter, Device::Type::kCpu, compat::Binding<Op>::fixed_cpu_slot>;
using CpuAten = compat::fixed_import::PinnedGroup<
    CpuOperator<avg_pool, AvgPool2d, CpuAtenAvgPool2d>,
    CpuOperator<clip, Clip, CpuAtenClip>,
    CpuOperator<expand_copy, ExpandCopy, CpuAtenExpandCopy>,
    CpuOperator<hardsigmoid, Hardsigmoid, CpuAtenHardsigmoid>,
    CpuOperator<matmul, Matmul, CpuAtenMatmul>,
    CpuOperator<mean, Mean, CpuAtenMean>,
    CpuOperator<permute_copy, PermuteCopy, CpuAtenPermuteCopy>,
    CpuOperator<slice_copy, SliceCopy, CpuAtenSliceCopy>,
    CpuOperator<max_pool, MaxPool2dWithIndices, CpuAtenMaxPool2dWithIndices>,
    CpuOperator<batch_norm, NativeBatchNorm, CpuAtenNativeBatchNorm>>;
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_cpu_shared(Registry &);

INFINIOPS_INTERNAL void register_infinitensor_cpu_aten(Registry &registry) {
  register_infinitensor_cpu_shared(registry);
#ifdef INFINIOPS_FIXED_CPU_ATEN_ROUTES
  compat::fixed_import::Assembly<CpuAten>::attach(registry);
#else
  CpuAten::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops
