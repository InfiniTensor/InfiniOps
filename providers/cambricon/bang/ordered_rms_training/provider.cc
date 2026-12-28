#include "kernel.h"
#include "../../cnnl/common/workspace.h"
#include <infini/ops/contracts/div_tensor.h>
#include <infini/ops/contracts/ordered_rms_norm.h>
#include <infini/ops/contracts/ordered_rms_norm_backward.h>
#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/sum.h>
#include <infini/rt/extensions.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>

namespace {
using namespace infini::ops;
using namespace cambricon::ordered;
namespace rt = infini::rt::runtime;
using F = contracts::OrderedRmsNorm;
using B = contracts::OrderedRmsNormBackward;
using Sum = contracts::Sum;
using Root = contracts::Sqrt;
using Div = contracts::DivTensor;
constexpr auto device = Device::Type::kCambricon;
constexpr auto fp = DataType::kFloat32;
const Policy sum_policy{std::string("cambricon.cnnl.sum:") + Sum::hash};
const Policy sqrt_policy{std::string("cambricon.cnnl.sqrt:") + Root::hash};
const Policy div_policy{std::string("cambricon.cnnl.div_tensor:") + Div::hash};
const Sum::Attrs across_width{std::vector<int64_t>{1}, false};
const Sum::Attrs across_tokens{std::vector<int64_t>{0}, false};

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

// Metadata-only during preparation. Rebuild every pointer from the current
// workspace on execution. The three child plans share the aligned tail.
struct Layout {
  Device dev;
  std::size_t n, width;
  float *base;
  bool dw;
  std::size_t matrix() const { return n * width; }
  std::size_t stride() const { return ((n + 63) / 64) * 64; }
  std::size_t vectors() const { return matrix() * (dw ? 2 : 1); }
  std::size_t bytes() const {
    return (vectors() + stride() * 4 + (dw ? width : 0)) * sizeof(float);
  }
  float *ptr(std::size_t off) const { return base ? base + off : nullptr; }
  float *vec(int i) const { return ptr(vectors() + i * stride()); }
  Sum::Args rows() const {
    return {Tensor(base, {n, width}, fp, dev), Tensor(vec(0), {n}, fp, dev)};
  }
  Sum::Args columns() const {
    return {Tensor(ptr(matrix()), {n, width}, fp, dev), Tensor(vec(4), {width}, fp, dev)};
  }
  Tensor stat(float *p) const { return Tensor(p, {1, n, 1}, fp, dev); }
  Root::Args root() const { return {stat(vec(1)), stat(vec(2))}; }
  Div::Args inverse(const Tensor &r) const { return {stat(vec(3)), stat(vec(2)), stat(floats(r))}; }
};

template<class C>
class Ordered final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool back = std::is_same_v<C, B>;
  void *context_;
  std::size_t bytes_;
  std::optional<sdk::Plan<Sum>> rows_, cols_;
  std::optional<sdk::Plan<Root>> root_;
  std::optional<sdk::Plan<Div>> inverse_;

  static Layout layout(const Args &a, float *base = nullptr) {
    bool dw = false;
    if constexpr (back) dw = a.dw.has_value();
    return {a.x.device(), a.x.size(0), a.x.size(1), base, dw};
  }

public:
  static Support accepts(const Context &c, const Args &a, const Attrs &) {
    // The vector kernel pads to 64 rows. Bound every matrix offset and
    // scratch extent before constructing the child plans or narrowing to int.
    static_assert(max_rows<model_width> % 64 == 0 && max_rows<head_width> % 64 == 0);
    static_assert(max_rows<model_width> <= std::numeric_limits<int>::max() / model_width);
    static_assert(max_rows<head_width> <= std::numeric_limits<int>::max() / head_width);
    if (a.x.size(1) == head_width) {
      if (a.x.size(0) > max_rows<head_width>)
        return Support::No("too many ordered RMSNorm head rows");
      if constexpr (back) {
        if (a.dskip) return Support::No("no residual for ordered RMSNorm head rows");
      } else {
        if (a.skip) return Support::No("no residual for ordered RMSNorm head rows");
      }
    } else if (a.x.size(1) != model_width || a.x.size(0) > max_rows<model_width>) {
      return Support::No("unsupported ordered RMSNorm shape");
    }
    bool dense = true;
    C::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
      dense = dense && t.IsContiguous();
    });
    if (!dense)
      return Support::No("ordered MLU RMSNorm requires contiguous operands");
    int isa = 0, current = -1;
    cnrtDeviceProp_t prop{};
    if (!owner(c) || cnrtGetDevice(&current) != cnrtSuccess || current < 0 ||
        static_cast<std::size_t>(current) != c.device.index() ||
        cnrtGetDeviceProperties(&prop, current) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0 ||
        cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, current) != cnrtSuccess || isa != 592)
      return Support::No("ordered RMSNorm requires an owned MLU590-M9D native queue");
    return Support::Yes();
  }
  static Support children(const sdk::Registry &reg, const Context &c, const Args &a, const Attrs &) {
    auto l = layout(a);
    auto status = reg.can_prepare<Sum>(c, l.rows(), across_width, sum_policy);
    if (!status) return status;
    if constexpr (back) {
      if (a.dw) return reg.can_prepare<Sum>(c, l.columns(), across_tokens, sum_policy);
    } else {
      status = reg.can_prepare<Root>(c, l.root(), {}, sqrt_policy);
      if (status) status = reg.can_prepare<Div>(c, l.inverse(a.r), {}, div_policy);
    }
    return status;
  }
  Ordered(const sdk::Registry &reg, const Context &c, const Args &a) : context_(owner(c)) {
    if (!context_) throw std::invalid_argument("missing ordered RMSNorm context");
    auto l = layout(a);
    rows_.emplace(reg.prepare<Sum>(c, l.rows(), across_width, sum_policy));
    auto scratch = rows_->workspace_size_in_bytes();
    if constexpr (back) {
      if (a.dw) {
        cols_.emplace(reg.prepare<Sum>(c, l.columns(), across_tokens, sum_policy));
        scratch = std::max(scratch, cols_->workspace_size_in_bytes());
      }
    } else {
      root_.emplace(reg.prepare<Root>(c, l.root(), {}, sqrt_policy));
      inverse_.emplace(reg.prepare<Div>(c, l.inverse(a.r), {}, div_policy));
      scratch = std::max({scratch, root_->workspace_size_in_bytes(), inverse_->workspace_size_in_bytes()});
    }
    if (scratch > std::numeric_limits<std::size_t>::max() - l.bytes())
      throw std::overflow_error("ordered RMSNorm workspace overflow");
    bytes_ = l.bytes() + scratch;
  }
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  Support binding_support(const Context &c) const override {
    return owner(c) == context_ ? Support::Yes() : Support::No("ordered RMSNorm context changed");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    using rules::norm_gate::ptr;
    if constexpr (back)
      cambricon::cnnl::check_workspace(c, bytes_, {&a.dy, ptr(a.dsum), &a.x, &a.w, &a.r,
                                                   &a.dx, ptr(a.dskip), ptr(a.dw)});
    else
      cambricon::cnnl::check_workspace(c, bytes_, {&a.x, ptr(a.skip), &a.w, ptr(a.sum), &a.y, &a.r});
    auto l = layout(a, static_cast<float *>(c.workspace));
    auto sub = c;
    sub.workspace = l.base + l.bytes() / sizeof(float);
    sub.workspace_size_in_bytes = bytes_ - l.bytes();
    auto q = static_cast<cnrtQueue_t>(c.stream);
    Rows data{read(a.x), read(a.w), int(l.n), int(l.width), nullptr, floats(a.r)};
    data.matrix = l.base;
    data.rows = l.vec(0);
    rows_->validate_execution(sub, l.rows());
    if constexpr (back) {
      data.second = read(a.dy);
      data.out = write(a.dx);
      if (a.dsum) data.dsum = read(*a.dsum);
      if (a.dskip) data.residual = write(*a.dskip);
      if (a.dw) {
        data.dw = write(*a.dw);
        data.products = l.ptr(l.matrix());
        data.cols = l.vec(4);
        cols_->validate_execution(sub, l.columns());
      }
      products(q, data);
      if (a.dw) cols_->run(sub, l.columns());
      rows_->run(sub, l.rows());
      gradients(q, data);
    } else {
      data.out = write(a.y);
      if (a.skip) {
        data.second = read(*a.skip);
        data.residual = write(*a.sum);
      }
      root_->validate_execution(sub, l.root());
      inverse_->validate_execution(sub, l.inverse(a.r));
      square(q, data);
      rows_->run(sub, l.rows());
      scale(q, data, v.eps, l.vec(1), l.vec(3));
      root_->run(sub, l.root());
      inverse_->run(sub, l.inverse(a.r));
      if (a.sum) data.x = read(*a.sum);
      output(q, data);
    }
  }
};

template<class C> void add(sdk::Registry &r) {
  const auto id = std::string("cambricon.bang.ordered.") + C::key;
  r.add_composed<C>(id, device, Ordered<C>::accepts, Ordered<C>::children,
    [](const sdk::Registry &local, const Context &c, const typename C::Args &a,
       const typename C::Attrs &) { return std::make_unique<Ordered<C>>(local, c, a); });
  r.set_default<C>(device, id);
}
struct OrderedTraining {
  static void publish(sdk::Registry &);
};
void OrderedTraining::publish(sdk::Registry &r) {
  add<contracts::OrderedRmsNorm>(r);
  add<contracts::OrderedRmsNormBackward>(r);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, OrderedTraining)
