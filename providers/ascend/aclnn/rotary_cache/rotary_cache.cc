#include <infini/ops/contracts/rotary_cache.h>
#include "../common/launch.h"
#include <aclnnop/aclnn_arange.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_pow.h>
#include <aclnnop/aclnn_reciprocal.h>
#include <aclnnop/aclnn_cos.h>
#include <aclnnop/aclnn_sin.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_copy.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryCache;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
using AclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using AclScalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;
struct DeviceFree {
  void operator()(void *p) const noexcept {
    if (p) (void)aclrtFree(p);
  }
};
struct ScalarValues {
  std::int64_t zero, end, step, endpos, one;
  float factor, base;
};
AclTensor tensor(const Tensor &t) {
  AclTensor result(BuildAclTensor(t), aclDestroyTensor);
  if (!result) throw std::runtime_error("RotaryCache aclCreateTensor failed");
  return result;
}
AclScalar scalar(const void *value, aclDataType type) {
  AclScalar result(aclCreateScalar(const_cast<void *>(value), type), aclDestroyScalar);
  if (!result) throw std::runtime_error("RotaryCache aclCreateScalar failed");
  return result;
}
#define SUBMIT(op, ...) do { \
  std::uint64_t bytes = 0; aclOpExecutor *executor = nullptr; \
  check(op##GetWorkspaceSize(__VA_ARGS__, &bytes, &executor), #op "GetWorkspaceSize"); \
  if (!executor) throw std::runtime_error(#op " returned no executor"); \
  auto *workspace = eager_.get(ctx, bytes); \
  check(op(workspace, bytes, executor, stream), #op); \
} while (false)

bool scratch_size(const Tensor &out, std::size_t &bytes) {
  const auto n = out.size(0), h = out.size(1) / 2;
  constexpr auto limit = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
  if (n > 16777216 || out.size(1) > 16777216 || h > limit / 4 || n > limit - 4 * h ||
      (h && n > (limit - 4 * h - n) / h / 3)) return false;
  bytes = (4 * h + n + 3 * n * h) * sizeof(float);
  return true;
}
class Plan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
  std::size_t bytes_;
public:
  explicit Plan(const Contract::Args &a) {
    if (!scratch_size(a.out, bytes_))
      throw std::overflow_error("RotaryCache scratch overflow");
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto n = a.out.size(0), d = a.out.size(1), h = d / 2;
    auto stream = static_cast<aclrtStream>(ctx.stream);
    void *raw = nullptr;
    check(aclrtMalloc(&raw, bytes_, ACL_MEM_MALLOC_NORMAL_ONLY), "RotaryCache scratch allocation");
    std::unique_ptr<void, DeviceFree> scratch(raw);
    auto *cursor = static_cast<float *>(scratch.get());
    auto allocate = [&](const Tensor::Shape &shape, std::size_t elements) {
      Tensor t(cursor, shape, DataType::kFloat32, ctx.device);
      cursor += elements;
      return t;
    };
    const auto index = allocate({h}, h);
    const auto fraction = allocate({h}, h);
    const auto frequency = allocate({h}, h);
    const auto inverse = allocate({h}, h);
    const auto positions = allocate({n, 1}, n);
    const auto angles = allocate({n, h}, n * h);
    const auto cosine = allocate({n, h}, n * h);
    const auto sine = allocate({n, h}, n * h);
    Tensor invrow(const_cast<void *>(inverse.data()), Tensor::Shape{1,h}, DataType::kFloat32, ctx.device);
    auto out_half = [&](std::size_t offset) {
      return Tensor(static_cast<char *>(const_cast<void *>(a.out.data())) + offset * a.out.element_size(),
                    Tensor::Shape{n,h}, a.out.dtype(), ctx.device,
                    Tensor::Strides{static_cast<Tensor::Stride>(d), 1});
    };
    auto i=tensor(index), f=tensor(fraction), fr=tensor(frequency), inv=tensor(inverse), p=tensor(positions),
         a0=tensor(angles), cs=tensor(cosine), sn=tensor(sine), ir=tensor(invrow), co=tensor(out_half(0)), so=tensor(out_half(h));
    auto values = std::make_unique<ScalarValues>(ScalarValues{0, std::int64_t(d), 2, std::int64_t(n), 1,
                                                              1.0f / float(d), float(attrs.base)});
    auto z=scalar(&values->zero,ACL_INT64), e=scalar(&values->end,ACL_INT64), s=scalar(&values->step,ACL_INT64),
         ep=scalar(&values->endpos,ACL_INT64), o=scalar(&values->one,ACL_INT64),
         fac=scalar(&values->factor,ACL_FLOAT), b=scalar(&values->base,ACL_FLOAT);
    try {
      SUBMIT(aclnnArange,z.get(),e.get(),s.get(),i.get());
      SUBMIT(aclnnMuls,i.get(),fac.get(),f.get());
      SUBMIT(aclnnPowScalarTensor,b.get(),f.get(),fr.get());
      SUBMIT(aclnnReciprocal,fr.get(),inv.get());
      SUBMIT(aclnnArange,z.get(),ep.get(),o.get(),p.get());
      SUBMIT(aclnnMul,p.get(),ir.get(),a0.get());
      SUBMIT(aclnnCos,a0.get(),cs.get());
      SUBMIT(aclnnSin,a0.get(),sn.get());
      if (a.out.dtype() == DataType::kFloat32) {
        SUBMIT(aclnnInplaceCopy,co.get(),cs.get());
        SUBMIT(aclnnInplaceCopy,so.get(),sn.get());
      } else {
        SUBMIT(aclnnCast,cs.get(),ToAclDtype(a.out.dtype()),co.get());
        SUBMIT(aclnnCast,sn.get(),ToAclDtype(a.out.dtype()),so.get());
      }
      check(aclrtSynchronizeStream(stream), "RotaryCache stream completion");
    } catch (...) {
      // Do not release descriptors while any earlier operation may still use them.
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        i.release(); f.release(); fr.release(); inv.release(); p.release();
        a0.release(); cs.release(); sn.release(); ir.release(); co.release(); so.release();
        z.release(); e.release(); s.release(); ep.release(); o.release(); fac.release(); b.release();
        scratch.release(); values.release();
      }
      throw;
    }
  }
};
#undef SUBMIT
struct ascend_aclnn_rotary_cache final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_rotary_cache::publish(sdk::Registry &registry) {
  const auto id = std::string("ascend.aclnn.rotary_cache:") + Contract::hash;
  registry.add<Contract>({id,Contract::hash,
    [](const Context &ctx,const Contract::Args &a,const Contract::Attrs &) {
      std::size_t bytes = 0;
      int current = -1;
      if(ctx.device.type()!=device || !ctx.stream ||
         (a.out.dtype()!=DataType::kFloat16 && a.out.dtype()!=DataType::kBFloat16 && a.out.dtype()!=DataType::kFloat32) ||
         !scratch_size(a.out,bytes) ||
         aclrtGetDevice(&current)!=ACL_SUCCESS || current!=ctx.device.index())
        return Support::No("Ascend RotaryCache requires FP16/BF16/FP32, an explicit stream, active device and bounded FP32 geometry");
      return Support::Yes();
    },
    [](const Context &,const Contract::Args &a,const Contract::Attrs &) {return std::make_unique<Plan>(a);},device});
  registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_rotary_cache)
