#include <infini/ops/contracts/bool_and.h>
#include <infini/ops/contracts/less_equal_int64.h>
#include <infini/ops/contracts/where_tensor.h>
#include "../common/launch.h"
#include "mask_layout.h"
#include <aclnnop/aclnn_le_tensor.h>
#include <aclnnop/aclnn_logical_and.h>
#include <aclnnop/aclnn_s_where.h>
#include <limits>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using And = contracts::BoolAnd;
using Le = contracts::LessEqualInt64;
using Where = contracts::WhereTensor;
constexpr auto device = Device::Type::kAscend;

// Match a physically dense operand, optionally expanded along singleton axes.
// Preserve the full output shape. A zero-stride axis reads one element only.
bool broadcast_dense(const Tensor &x) {
  if (x.ndim() > 8) return false;
  std::size_t step = 1;
  for (auto i = x.ndim(); i > 0; --i) {
    auto n = x.size(i - 1);
    if (n <= 1 || !x.strides()[i - 1]) continue;
    if (x.strides()[i - 1] != step || step > INT64_MAX / n) return false;
    step *= n;
  }
  return true;
}

// Reducing a mask by halves creates narrow views with a gap between rows.
// A descriptor starts at the view's data pointer, including for the right half.
// Bound its storage by the last reachable element, not the parent allocation.
int64_t bool_span(const Tensor &x) {
  if (x.ndim() > 8 || x.dtype() != DataType::kBool) return 0;
  std::uint64_t span = 1;
  for (auto i = x.ndim(); i > 0; --i) {
    const auto n = x.size(i - 1);
    const auto stride = static_cast<std::uint64_t>(x.strides()[i - 1]);
    if (n <= 1 || !stride) continue;
    if (stride < span || stride > (INT64_MAX - span) / (n - 1)) return 0;
    span += (n - 1) * stride;
  }
  return static_cast<int64_t>(span);
}

template<class C> bool supported_input(const Tensor &x) {
  if (broadcast_dense(x)) return true;
  if constexpr (std::is_same_v<C, And>)
    return predicates::packed_mask_view(x.shape(), x.strides()) && bool_span(x) > 0;
  return false;
}

// Keep logical extents even when every input expands along the same axis.
// The pinned Tensor cache maps numeric types but has no Bool dtype mapping.
class Descriptor {
  struct Release {
    void operator()(aclTensor *tensor) const {
      if (IsAclRuntimeAlive()) aclDestroyTensor(tensor);
    }
  };
  AclTensorCache cache_;
  std::unique_ptr<aclTensor, Release> expanded_bool_;

public:
  Descriptor() = default;
  explicit Descriptor(const Tensor &x) {
    if (x.dtype() != DataType::kBool)
      cache_ = AclTensorCache(x);
    else if (x.IsContiguous())
      cache_ = AclTensorCache({x.shape().begin(), x.shape().end()}, ACL_BOOL, nullptr);
  }

  aclTensor *get(const Tensor &x) {
    if (x.dtype() != DataType::kBool || x.IsContiguous())
      return bind(cache_, x);
    auto *data = const_cast<void *>(x.data());
    if (expanded_bool_) {
      check(aclSetRawTensorAddr(expanded_bool_.get(), data), "Ascend expanded Bool rebind");
    } else {
      std::vector<int64_t> shape(x.shape().begin(), x.shape().end());
      std::vector<int64_t> strides(x.strides().begin(), x.strides().end());
      const int64_t storage = bool_span(x);
      if (!storage) throw std::runtime_error("Ascend invalid Bool view span");
      expanded_bool_.reset(aclCreateTensor(shape.data(), shape.size(), ACL_BOOL,
          strides.data(), 0, ACL_FORMAT_ND, &storage, 1, data));
      if (!expanded_bool_)
        throw std::runtime_error("Ascend could not bind an expanded Bool descriptor");
    }
    return expanded_bool_.get();
  }
};

template <class C> class Plan final : public sdk::Implementation<C> {
  ascend::aclnn::EagerWorkspace eager_;
  Descriptor x_, y_, z_, mask_;
public:
  explicit Plan(const typename C::Args &a)
      : x_(a.input), y_(a.other), z_(a.out) {
    if constexpr (std::is_same_v<C, Where>) mask_ = Descriptor(a.mask);
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) override {
    if (!a.out.numel()) return;
    auto *x = x_.get(a.input), *y = y_.get(a.other), *z = z_.get(a.out);
    auto stream = static_cast<aclrtStream>(ctx.stream);
    uint64_t bytes = 0;
    aclOpExecutor *exec = nullptr;
    auto submit = [&](auto launch, const char *name) {
      if (!exec) throw std::runtime_error(std::string(name) + " missing executor");
      auto *scratch = eager_.get(ctx, bytes);
      check(launch(scratch, bytes, exec, stream), name);
    };
    if constexpr (std::is_same_v<C, Where>) {
      check(aclnnSWhereGetWorkspaceSize(mask_.get(a.mask), x, y, z, &bytes, &exec),
            "Ascend WhereTensor query");
      submit(aclnnSWhere, "Ascend WhereTensor");
    } else if constexpr (std::is_same_v<C, Le>) {
      check(aclnnLeTensorGetWorkspaceSize(x, y, z, &bytes, &exec), "Ascend LessEqualInt64 query");
      submit(aclnnLeTensor, "Ascend LessEqualInt64");
    } else {
      check(aclnnLogicalAndGetWorkspaceSize(x, y, z, &bytes, &exec), "Ascend BoolAnd query");
      submit(aclnnLogicalAnd, "Ascend BoolAnd");
    }
  }
};

template<class C> void add(sdk::Registry &r, std::string id) {
  id += C::hash;
  r.add<C>({id, C::hash,
    [](const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
      int current = -1;
      if (ctx.device.type() != device || !ctx.stream || aclrtGetDevice(&current) != ACL_SUCCESS ||
          current != ctx.device.index() || !a.out.IsContiguous() ||
          !supported_input<C>(a.input) || !supported_input<C>(a.other))
        return Support::No("Ascend predicates need supported input strides and an active device stream");
      if constexpr (std::is_same_v<C, Where>) {
        if (!broadcast_dense(a.mask))
          return Support::No("Ascend WhereTensor requires a dense broadcast mask");
      }
      return Support::Yes();
    },
    [](const Context &, const typename C::Args &a, const typename C::Attrs &) {
      return std::make_unique<Plan<C>>(a);
    }, device});
  r.set_default<C>(device, id);
}

struct ascend_aclnn_predicates final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_predicates::publish(sdk::Registry &r) {
  add<And>(r, "ascend.aclnn.bool_and:");
  add<Le>(r, "ascend.aclnn.less_equal_int64:");
  add<Where>(r, "ascend.aclnn.where_tensor:");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_predicates)
