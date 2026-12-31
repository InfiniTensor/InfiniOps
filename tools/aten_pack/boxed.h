#pragma once
#include "execution.h"
#include <algorithm>
#include <initializer_list>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/stack.h>
#include <ATen/ops/view_as_complex.h>
#include <ATen/ops/view_as_real.h>

namespace infini::ops::aten_ops::boxed {
using Stack = std::vector<c10::IValue>;
inline void push(Stack &s, const Tensor &t) { s.emplace_back(view(t)); }
inline void push(Stack &s, const std::vector<Tensor> &ts) {
  c10::List<at::Tensor> list;
  for (auto &t : ts) list.push_back(view(t));
  s.emplace_back(std::move(list));
}
inline void push_complex(Stack &s, const Tensor &t) {
  s.emplace_back(at::view_as_complex(view(t)));
}
inline void push_indices(Stack &s, const std::vector<Tensor> &ts) {
  c10::List<c10::optional<at::Tensor>> list;
  for (const auto &t : ts) list.push_back(view(t));
  s.emplace_back(std::move(list));
}
template<typename T> void push(Stack &s, const T &v) { s.emplace_back(v); }
template<typename T> void push(Stack &s, const std::optional<T> &v) {
  if (v) push(s, *v);
  else s.emplace_back();
}

// The dense contract has already checked disjoint byte ranges, nonempty
// contiguous storage and the context. A mismatch here must not mutate the
// stack or destination. Never retry after a device call starts.
inline bool try_pointwise_out(const c10::OperatorHandle &op, Stack &args,
                              const Tensor &dst,
                              std::initializer_list<std::pair<at::ScalarType, at::ScalarType>> allowed) {
  auto out = view(dst);
  const auto dtype = args.at(0).toTensor().scalar_type();
  const auto types = std::make_pair(dtype, out.scalar_type());
  if (!out.is_contiguous() || std::find(allowed.begin(), allowed.end(), types) == allowed.end())
    return false;
  for (const auto &arg : args) {
    const auto &input = arg.toTensor();
    if (input.scalar_type() != dtype || input.device() != out.device() ||
        input.sizes() != out.sizes() || !input.is_contiguous())
      return false;
  }
  auto *data = out.data_ptr();
  args.emplace_back(out);
  op.callBoxed(&args);
  TORCH_CHECK(args.size() == 1 && args.front().toTensor().is_same(out) &&
              out.data_ptr() == data, "ATen replaced the output view");
  return true;
}

// A boxed functional call owns its results. Validate every result before
// writing any of them into caller-owned storage. Never resize or cast.
class Results {
  std::vector<std::pair<at::Tensor, at::Tensor>> copies_;
  void add(const Tensor &dst, at::Tensor src) {
    auto out = view(dst);
    TORCH_CHECK(src.defined() && src.device() == out.device() &&
                src.scalar_type() == out.scalar_type() &&
                src.sizes() == out.sizes() && src.layout() == at::kStrided,
                "ATen output incompatible with destination");
    copies_.emplace_back(std::move(out), std::move(src));
  }
public:
  void check_complex(const Tensor &dst, const c10::IValue &value) {
    add(dst, at::view_as_real(value.toTensor().resolve_conj()));
  }
  void check(const Tensor &dst, const c10::IValue &v) { add(dst, v.toTensor()); }
  void check(const std::vector<Tensor> &dst, const c10::IValue &v) {
    auto list = v.toTensorList();
    TORCH_CHECK(list.size() == dst.size(), "wrong output list length");
    for (size_t i = 0; i < dst.size(); ++i) add(dst[i], list.get(i));
  }
  void commit() {
    for (auto &p : copies_) p.first.copy_(p.second);
  }
};
} // namespace infini::ops::aten_ops::boxed
