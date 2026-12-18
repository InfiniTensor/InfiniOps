#ifndef INFINI_OPS_BASE_MHC_PRE_H_
#define INFINI_OPS_BASE_MHC_PRE_H_

#define INFINI_OPS_MHC_PRE_PACKED_OUTPUT 1
#include "common/mhc.h"
#include "operator.h"

namespace infini::ops {

class MhcPre : public Operator<MhcPre> {
 public:
  MhcPre(const Tensor input, const Tensor fn, const Tensor scale,
         const Tensor base, const double norm_eps, const double hc_eps,
         const int64_t sinkhorn_iters, Tensor out, Tensor post, Tensor comb) {
    assert(input.ndim() == 3 && input.size(1) == 4 && input.size(2) &&
           norm_eps > 0 && hc_eps > 0 && sinkhorn_iters >= 1 &&
           sinkhorn_iters <= INT32_MAX &&
           "`MhcPre` requires [T,4,D] and positive eps/iterations.");
    const auto t = input.size(0), d = input.size(2);
    const auto dev = input.device();
    using mhc_detail::CheckTensor;
    CheckTensor(input, DataType::kBFloat16, {t, 4, d}, dev);
    CheckTensor(fn, DataType::kFloat32, {24, 4 * d}, dev);
    CheckTensor(scale, DataType::kFloat32, {3}, dev);
    CheckTensor(base, DataType::kFloat32, {24}, dev);
    CheckTensor(out, DataType::kBFloat16, {t, d}, dev);
    CheckTensor(post, DataType::kFloat32, {t, 4}, dev);
    CheckTensor(comb, DataType::kFloat32, {t, 4, 4}, dev);
    mhc_detail::CheckDisjoint(out, {input, fn, scale, base, post, comb});
    mhc_detail::CheckDisjoint(post, {input, fn, scale, base, comb});
    mhc_detail::CheckDisjoint(comb, {input, fn, scale, base});
  }

  MhcPre(const Tensor input, const Tensor fn, const Tensor scale,
         const Tensor base, const Tensor layer_norm_weight,
         const double norm_eps, const double hc_eps,
         const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
         Tensor post, Tensor comb)
      : MhcPre{input,          fn,  scale, base, norm_eps, hc_eps,
               sinkhorn_iters, out, post,  comb} {
    mhc_detail::CheckTensor(layer_norm_weight, DataType::kBFloat16,
                            {input.size(2)}, input.device());
    assert(layer_norm_eps > 0);
    mhc_detail::CheckDisjoint(out, {layer_norm_weight});
    mhc_detail::CheckDisjoint(post, {layer_norm_weight});
    mhc_detail::CheckDisjoint(comb, {layer_norm_weight});
  }

  // Optional decode output for an immediately following block-FP8 linear.
  MhcPre(const Tensor input, const Tensor fn, const Tensor scale,
         const Tensor base, const Tensor layer_norm_weight,
         const double norm_eps, const double hc_eps,
         const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
         Tensor post, Tensor comb, Tensor packed, Tensor packed_scales)
      : MhcPre{
            input,    fn,     scale,          base,           layer_norm_weight,
            norm_eps, hc_eps, sinkhorn_iters, layer_norm_eps, out,
            post,     comb} {
    const auto t = input.size(0);
    if (!t || t > 32 || input.size(2) != 4096 || sinkhorn_iters != 20 ||
        packed.shape() != Tensor::Shape{t, 4096} ||
        packed.dtype() != DataType::kUInt8 ||
        packed_scales.shape() != Tensor::Shape{t, 32} ||
        packed_scales.dtype() != DataType::kFloat32 ||
        packed.device() != input.device() ||
        packed_scales.device() != input.device() || !packed.IsContiguous() ||
        !packed_scales.IsContiguous())
      throw std::invalid_argument("Invalid mHC packed output layout");
    mhc_detail::CheckDisjoint(
        packed, {input, fn, scale, base, layer_norm_weight, out, post, comb,
                 packed_scales});
    mhc_detail::CheckDisjoint(
        packed_scales,
        {input, fn, scale, base, layer_norm_weight, out, post, comb});
  }

  virtual void operator()(const Tensor input, const Tensor fn,
                          const Tensor scale, const Tensor base,
                          const Tensor layer_norm_weight, const double norm_eps,
                          const double hc_eps, const int64_t sinkhorn_iters,
                          const float layer_norm_eps, Tensor out, Tensor post,
                          Tensor comb, Tensor packed,
                          Tensor packed_scales) const = 0;

  virtual void operator()(const Tensor input, const Tensor fn,
                          const Tensor scale, const Tensor base,
                          const double norm_eps, const double hc_eps,
                          const int64_t sinkhorn_iters, Tensor out, Tensor post,
                          Tensor comb) const = 0;

  virtual void operator()(const Tensor input, const Tensor fn,
                          const Tensor scale, const Tensor base,
                          const Tensor layer_norm_weight, const double norm_eps,
                          const double hc_eps, const int64_t sinkhorn_iters,
                          const float layer_norm_eps, Tensor out, Tensor post,
                          Tensor comb) const = 0;
};

}  // namespace infini::ops
#endif
