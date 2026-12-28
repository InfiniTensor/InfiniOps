#include "kernel.h"
#include "../../cnnl/common/workspace.h"
#include <infini/ops/contracts/div_tensor.h>
#include <infini/ops/contracts/frozen_rms_norm.h>
#include <infini/ops/contracts/frozen_rms_norm_backward.h>
#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/sum.h>
#include <infini/rt/extensions.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>

namespace {
using namespace infini::ops;
using namespace cambricon::frozen;
namespace rt = infini::rt::runtime;
using F = contracts::FrozenRmsNorm;
using B = contracts::FrozenRmsNormBackward;
using Sum = contracts::Sum;
using Root = contracts::Sqrt;
using Div = contracts::DivTensor;
constexpr auto device = Device::Type::kCambricon;
constexpr auto fp = DataType::kFloat32;
const Policy sum_policy{std::string("cambricon.cnnl.sum:") + Sum::hash};
const Policy sqrt_policy{std::string("cambricon.cnnl.sqrt:") + Root::hash};
const Policy div_policy{std::string("cambricon.cnnl.div_tensor:") + Div::hash};
const Sum::Attrs across_width{std::vector<int64_t>{1}, false};

void *owner(const Context &c) {
  if (c.device.type() != device || !c.stream) return nullptr;
  auto g = rt::CurrentGraphContext(static_cast<cnrtQueue_t>(c.stream));
  if (!g.valid() || g.scope != rt::GraphContext::Scope::Native || g.device != c.device)
    return nullptr;
  return g.context;
}

const Word *read(const Tensor &t) { return static_cast<const Word *>(t.data()); }
Word *write(const Tensor &t) { return const_cast<Word *>(read(t)); }
float *floats(const Tensor &t) { return static_cast<float *>(const_cast<void *>(t.data())); }

// All regions start on a 256-byte boundary. Child plans share the final
// scratch region and execute serially on the caller's queue.
struct Layout {
  Device dev;
  std::size_t n, width;
  float *base;
  std::size_t stride() const { return ((n + 63) / 64) * 64; }
  std::size_t bytes(bool back) const {
    return (n * width + stride() * (back ? 1 : 4)) * sizeof(float);
  }
  float *vec(int i) const { return base ? base + n * width + i * stride() : nullptr; }
  Sum::Args rows() const {
    return {Tensor(base, {n, width}, fp, dev), Tensor(vec(0), {n}, fp, dev)};
  }
  Tensor stat(float *p) const { return Tensor(p, {1, n, 1}, fp, dev); }
  Root::Args root() const { return {stat(vec(1)), stat(vec(2))}; }
  Div::Args inverse(const Tensor &r) const { return {stat(vec(3)), stat(vec(2)), stat(floats(r))}; }
};

template<class C>
class Frozen final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool back = std::is_same_v<C, B>;
  void *context_;
  std::size_t bytes_;
  sdk::Plan<Sum> rows_;
  std::optional<sdk::Plan<Root>> root_;
  std::optional<sdk::Plan<Div>> inverse_;

  static Layout layout(const Args &a, float *base = nullptr) {
    return {a.x.device(), a.x.size(0), a.x.size(1), base};
  }

public:
  static Support accepts(const Context &c, const Args &a, const Attrs &) {
    static_assert(max_rows <= std::numeric_limits<int>::max() / wide);
    static_assert(narrow % 64 == 0 && wide % 64 == 0);
    if ((a.x.size(1) != narrow && a.x.size(1) != wide) || a.x.size(0) > max_rows)
      return Support::No("unsupported frozen RMSNorm shape");
    bool dense = true;
    C::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
      dense = dense && t.IsContiguous() && reinterpret_cast<std::uintptr_t>(t.data()) % 128 == 0;
    });
    if (!dense)
      return Support::No("frozen RMSNorm requires contiguous 128-byte aligned operands");
    int isa = 0, current = -1;
    cnrtDeviceProp_t prop{};
    if (!owner(c) || cnrtGetDevice(&current) != cnrtSuccess || current < 0 ||
        static_cast<std::size_t>(current) != c.device.index() ||
        cnrtGetDeviceProperties(&prop, current) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0 ||
        cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, current) != cnrtSuccess || isa != 592)
      return Support::No("frozen RMSNorm requires an owned MLU590-M9D native queue");
    return Support::Yes();
  }

  static Support children(const sdk::Registry &reg, const Context &c, const Args &a, const Attrs &) {
    auto l = layout(a);
    auto status = reg.can_prepare<Sum>(c, l.rows(), across_width, sum_policy);
    if constexpr (!back) {
      if (status) status = reg.can_prepare<Root>(c, l.root(), {}, sqrt_policy);
      if (status) status = reg.can_prepare<Div>(c, l.inverse(a.r), {}, div_policy);
    }
    return status;
  }

  Frozen(const sdk::Registry &reg, const Context &c, const Args &a)
      : context_(owner(c)), rows_(reg.prepare<Sum>(c, layout(a).rows(), across_width, sum_policy)) {
    if (!context_) throw std::invalid_argument("missing frozen RMSNorm context");
    auto l = layout(a);
    auto scratch = rows_.workspace_size_in_bytes();
    if constexpr (!back) {
      root_.emplace(reg.prepare<Root>(c, l.root(), {}, sqrt_policy));
      inverse_.emplace(reg.prepare<Div>(c, l.inverse(a.r), {}, div_policy));
      scratch = std::max({scratch, root_->workspace_size_in_bytes(), inverse_->workspace_size_in_bytes()});
    }
    if (scratch > std::numeric_limits<std::size_t>::max() - l.bytes(back))
      throw std::overflow_error("frozen RMSNorm workspace overflow");
    bytes_ = l.bytes(back) + scratch;
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  Support binding_support(const Context &c) const override {
    return owner(c) == context_ ? Support::Yes() : Support::No("frozen RMSNorm context changed");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if constexpr (back)
      cambricon::cnnl::check_workspace(c, bytes_, {&a.dy, &a.x, &a.w, &a.r, &a.dx});
    else
      cambricon::cnnl::check_workspace(c, bytes_, {&a.x, &a.w, &a.y, &a.r});
    auto l = layout(a, static_cast<float *>(c.workspace));
    auto sub = c;
    sub.workspace = l.base + l.bytes(back) / sizeof(float);
    sub.workspace_size_in_bytes = bytes_ - l.bytes(back);
    auto q = static_cast<cnrtQueue_t>(c.stream);
    Rows data{read(a.x), read(a.w), nullptr, floats(a.r), l.vec(0), l.base, nullptr,
              int(l.n), int(l.width)};
    rows_.validate_execution(sub, l.rows());
    if constexpr (back) {
      data.dy = read(a.dy);
      data.out = write(a.dx);
      submit(q, data, Products);
      rows_.run(sub, l.rows());
      submit(q, data, Gradients);
    } else {
      data.out = write(a.y);
      root_->validate_execution(sub, l.root());
      inverse_->validate_execution(sub, l.inverse(a.r));
      submit(q, data, Square);
      rows_.run(sub, l.rows());
      scale(q, data, v.eps, l.vec(1), l.vec(3));
      root_->run(sub, l.root());
      inverse_->run(sub, l.inverse(a.r));
      submit(q, data, Output);
    }
  }
};
template<class C> void add(sdk::Registry &r) {
  const auto id = std::string("cambricon.bang.frozen.") + C::key;
  r.add_composed<C>(id, device, Frozen<C>::accepts, Frozen<C>::children,
    [](const sdk::Registry &local, const Context &c, const typename C::Args &a,
       const typename C::Attrs &) { return std::make_unique<Frozen<C>>(local, c, a); });
  r.set_default<C>(device, id);
}
struct FrozenTraining {
  static void publish(sdk::Registry &);
};
void FrozenTraining::publish(sdk::Registry &r) {
  add<contracts::FrozenRmsNorm>(r);
  add<contracts::FrozenRmsNormBackward>(r);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, FrozenTraining)
