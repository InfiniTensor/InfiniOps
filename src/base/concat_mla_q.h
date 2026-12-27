#ifndef INFINI_OPS_BASE_CONCAT_MLA_Q_H_
#define INFINI_OPS_BASE_CONCAT_MLA_Q_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// Concatenate the no-PE and PE query projections of an MLA head into one packed
// query tensor.
class ConcatMlaQ : public Operator<ConcatMlaQ> {
 public:
  ConcatMlaQ(const Tensor ql_nope, const Tensor q_pe, Tensor q_out)
      : ql_nope_metadata_{ql_nope},
        q_pe_metadata_{q_pe},
        q_out_metadata_{q_out},
        device_index_{ql_nope.device().index()} {
    Validate(ql_nope, q_pe, q_out);
  }

  virtual void operator()(const Tensor ql_nope, const Tensor q_pe,
                          Tensor q_out) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor ql_nope, const Tensor q_pe,
                            Tensor q_out) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(ql_nope_metadata_, ql_nope) &&
           same_metadata(q_pe_metadata_, q_pe) &&
           same_metadata(q_out_metadata_, q_out) &&
           "`ConcatMlaQ` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor ql_nope_metadata_;
  const Tensor q_pe_metadata_;
  Tensor q_out_metadata_;

 private:
  void Validate(const Tensor ql_nope, const Tensor q_pe, Tensor q_out) const {
    assert((q_pe.device() == ql_nope.device() &&
            q_out.device() == ql_nope.device()) &&
           "`ConcatMlaQ` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_CONCAT_MLA_Q_H_
