#include <infini/ops/contracts/bool_and.h>
#include <infini/ops/contracts/less_equal_int64.h>
#include <infini/ops/contracts/where_tensor.h>
#include "../common/launch.h"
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

AclTensorCache descriptor(const Tensor &x) {
  std::vector<int64_t> shape(x.shape().begin(), x.shape().end());
  for (size_t i = 0; i < shape.size(); ++i)
    if (shape[i] > 1 && !x.strides()[i]) shape[i] = 1;
  auto dtype = x.dtype() == DataType::kBool ? ACL_BOOL : ToAclDtype(x.dtype());
  return AclTensorCache(std::move(shape), dtype, nullptr);
}

template <class C> class Plan final : public sdk::Implementation<C> {
  AclTensorCache x_, y_, z_, mask_;
public:
  explicit Plan(const typename C::Args &a)
      : x_(descriptor(a.input)), y_(descriptor(a.other)), z_(descriptor(a.out)) {
    if constexpr (std::is_same_v<C, Where>) mask_ = descriptor(a.mask);
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) override {
    if (!a.out.numel()) return;
    auto *x = bind(x_, a.input), *y = bind(y_, a.other), *z = bind(z_, a.out);
    auto stream = static_cast<aclrtStream>(ctx.stream);
    uint64_t bytes = 0;
    aclOpExecutor *exec = nullptr;
    auto submit = [&](auto launch, const char *name) {
      if (!exec) throw std::runtime_error(std::string(name) + " missing executor");
      auto &scratch = GetWorkspacePool().Ensure(stream, bytes);
      check(launch(scratch.buf, bytes, exec, stream), name);
    };
    if constexpr (std::is_same_v<C, Where>) {
      check(aclnnSWhereGetWorkspaceSize(bind(mask_, a.mask), x, y, z, &bytes, &exec),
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
          !broadcast_dense(a.input) || !broadcast_dense(a.other))
        return Support::No("Ascend predicates need dense broadcast inputs and an active device stream");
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

void register_predicates(sdk::Registry &r) {
  add<And>(r, "ascend.aclnn.bool_and:");
  add<Le>(r, "ascend.aclnn.less_equal_int64:");
  add<Where>(r, "ascend.aclnn.where_tensor:");
}
}
INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_predicates, register_predicates)
