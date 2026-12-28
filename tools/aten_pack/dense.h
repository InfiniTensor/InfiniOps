#ifndef INFINIOPS_ATEN_PACK_DENSE_H_
#define INFINIOPS_ATEN_PACK_DENSE_H_
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules::dense {
class Footprints {
  std::vector<const Tensor *> reads_, writes_;
  bool empty_output_ = false;
public:
  void read(const Tensor &t) { reads_.push_back(&t); }
  void write(const Tensor &t) { writes_.push_back(&t); }
  // Empty outputs have no storage footprint. The ATen Results check still
  // validates the exact device, layout, shape and dtype before any copy.
  void write_optional_empty(const Tensor &t) {
    const auto shape = t.shape();
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
      empty_output_ = true;
    else
      write(t);
  }
  template<class T> void write_optional_empty(const std::vector<T> &ts) {
    for (const auto &t : ts) write_optional_empty(t);
  }
  template<class T> void read(const std::optional<T> &t) { if (t) read(*t); }
  template<class T> void read(const std::vector<T> &ts) { for (auto &t : ts) read(t); }
  template<class T> void write(const std::vector<T> &ts) { for (auto &t : ts) write(t); }
  Support check(bool execution) const {
    using namespace unary_detail;
    if (writes_.empty() && !empty_output_) return Support::No("a materialized result is required");
    for (auto t : reads_) {
      std::size_t count;
      if (!element_count(*t, count) || !count || !t->IsContiguous())
        return Support::No("expected a nonempty dense input");
    }
    for (std::size_t i = 0; i < writes_.size(); ++i) {
      auto &out = *writes_[i];
      std::size_t count;
      if (!element_count(out, count) || !count || !out.IsContiguous())
        return Support::No("expected a nonempty dense output");
      auto ok = validate_storage(out, out, execution, Aliasing::ExactInput);
      if (!ok) return ok;
      for (auto t : reads_) {
        ok = validate_storage(*t, out, execution, Aliasing::Disjoint);
        if (!ok) return ok;
      }
      for (std::size_t j = 0; j < i; ++j) {
        ok = validate_storage(*writes_[j], out, execution, Aliasing::Disjoint);
        if (!ok) return ok;
      }
    }
    return Support::Yes();
  }
};
} // namespace infini::ops::rules::dense
#endif // INFINIOPS_ATEN_PACK_DENSE_H_
