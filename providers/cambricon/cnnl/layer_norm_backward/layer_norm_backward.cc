#include <infini/ops/contracts/layer_norm_backward.h>
#include "../common/runtime.h"
#include "../common/workspace.h"

#ifdef INFINIOPS_CAMBRICON_LN_PARAMETERS
#include "parameters.h"
#include <cstdlib>
#include <cstring>
#endif

#include <climits>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using Contract = contracts::LayerNormBackward;
constexpr auto device = Device::Type::kCambricon;
Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
  int current = -1;
  if (ctx.device.type() != device || !ctx.stream || cnrtGetDevice(&current) != cnrtSuccess ||
      current < 0 || static_cast<std::size_t>(current) != ctx.device.index())
    return Support::No("CNNL LayerNormBackward requires the owning current device and queue");
  if (a.input.dtype() != DataType::kBFloat16 || !a.input.numel() ||
      a.input.numel() > INT_MAX / 4 || !a.weight)
    return Support::No("CNNL LayerNormBackward requires nonempty affine BF16 with int32 indexing");
  return Support::Yes();
}

#ifdef INFINIOPS_CAMBRICON_LN_PARAMETERS
// Select at Plan creation so workspace sizing and execution always agree.
// The task layout reproduces only this CNNL version and device geometry.
bool ordered_gradients(const Contract::Args &a) {
  if (a.input.ndim() == 3 && a.input.size(0) != 1) return false;
  const auto rows = a.mean.numel(), width = a.input.size(-1);
  if (a.grad_input) {
    if (a.grad_weight || a.grad_bias || rows != 1025 || width != 1024) return false;
  } else {
    if (!a.grad_weight && !a.grad_bias) return false;
    if (!(rows == 1025 && (width == 1024 || width == 1025)) && !(rows == 4096 && width == 1152))
      return false;
  }
  const auto *mode = std::getenv("INFINIOPS_EXPERIMENTAL_BF16_LN");
  if (!mode || std::strcmp(mode, "2") != 0) return false;
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  const int ordinal = static_cast<int>(a.input.device().index());
  int clusters, cores, limit;
  return major == 2 && minor == 2 && patch == 14 &&
         cnrtGetDeviceProperties(&prop, ordinal) == cnrtSuccess &&
         std::strcmp(prop.name, "MLU590-M9D") == 0 &&
         cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, ordinal) == cnrtSuccess &&
         cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, ordinal) == cnrtSuccess &&
         cnrtDeviceGetAttribute(&limit, cnrtAttrMaxClusterPerUnionLimitTask, ordinal) == cnrtSuccess &&
         clusters == 8 && cores == 4 && limit == 8;
}
#endif

struct NormDeleter {
  void operator()(cnnlNormDescriptor_t desc) const noexcept { (void)cnnlDestroyNormDesc(desc); }
};
class Plan final : public sdk::Implementation<Contract> {
#ifdef INFINIOPS_CAMBRICON_LN_PARAMETERS
  int ordered_width_ = 0;
#endif
  vendor::Handle handle_;
  vendor::Descriptor input_, stats_, params_;
  std::unique_ptr<std::remove_pointer_t<cnnlNormDescriptor_t>, NormDeleter> norm_;
  std::size_t scratch_ = 0, total_ = 0, x_ = 0, w_ = 0, b_ = 0;
  std::size_t reserve(std::size_t elements) {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (total_ > max-255 || elements > (max-255-total_) / 2)
      throw std::overflow_error("CNNL LayerNormBackward workspace");
    const auto offset = (total_+255) & ~std::size_t(255);
    total_ = offset + 2*elements;
    return offset;
  }
public:
  explicit Plan(const Contract::Args &a) {
#ifdef INFINIOPS_CAMBRICON_LN_PARAMETERS
    if (ordered_gradients(a)) {
      ordered_width_ = static_cast<int>(a.input.size(-1));
      if (a.grad_input) return; // All dX scratch is per-task NRAM/WRAM.
      const int pitch = (ordered_width_ + 127) & ~127;
      const int vectors = a.grad_weight && a.grad_bias ? 2 : 1;
      total_ = 8 * vectors * pitch * sizeof(float);
      return;
    }
#endif
    const auto dtype = a.input.dtype();
    const int64_t dims[] = {static_cast<int64_t>(a.mean.numel()),
                             static_cast<int64_t>(a.input.size(a.input.ndim()-1))};
    const int64_t strides[] = {dims[1],1};
    handle_ = vendor::create_handle<true>();
    input_ = vendor::create_descriptor<true>(dtype,2,dims,strides);
    stats_ = vendor::create_descriptor<true>(DataType::kFloat32,1,dims,strides+1);
    params_ = vendor::create_descriptor<true>(dtype,1,dims+1,strides+1);
    cnnlNormDescriptor_t desc = nullptr;
    vendor::check<true>(cnnlCreateNormDesc(&desc) == CNNL_STATUS_SUCCESS,"cnnlCreateNormDesc");
    norm_.reset(desc);
    vendor::check<true>(cnnlGetLayerNormBackwardWorkspaceSize_v2(handle_.get(),input_.get(),
        params_.get(),params_.get(),1,&scratch_) == CNNL_STATUS_SUCCESS,
        "cnnlGetLayerNormBackwardWorkspaceSize_v2");
    total_ = scratch_;
    // CNNL always returns three gradients. Unrequested results live on
    // this stream in the caller-owned workspace, never in a persistent buffer.
    if (!a.grad_input) x_ = reserve(a.input.numel());
    if (!a.grad_weight) w_ = reserve(dims[1]);
    if (!a.grad_bias) b_ = reserve(dims[1]);
  }
  std::size_t workspace_size_in_bytes() const override { return total_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    vendor::check_workspace(ctx,total_,{&a.input,&a.grad_out,&a.mean,&a.rstd,&*a.weight,
        a.grad_input ? &*a.grad_input : nullptr, a.grad_weight ? &*a.grad_weight : nullptr,
        a.grad_bias ? &*a.grad_bias : nullptr});
#ifdef INFINIOPS_CAMBRICON_LN_PARAMETERS
    if (ordered_width_) {
      if (a.grad_input) {
        cambricon::layer_norm_input_gradient(static_cast<cnrtQueue_t>(ctx.stream),
            a.input.data(), a.grad_out.data(), a.mean.data(), a.rstd.data(),
            a.weight->data(), const_cast<void *>(a.grad_input->data()));
        return;
      }
      cambricon::layer_norm_parameters(static_cast<cnrtQueue_t>(ctx.stream),
          a.input.data(), a.grad_out.data(), a.mean.data(), a.rstd.data(),
          a.grad_weight ? const_cast<void *>(a.grad_weight->data()) : nullptr,
          a.grad_bias ? const_cast<void *>(a.grad_bias->data()) : nullptr,
          ctx.workspace, ordered_width_);
      return;
    }
#endif
    const auto address = [&](const auto &value, std::size_t offset) -> void * {
      if (value) return const_cast<void *>(value->data());
      return static_cast<char *>(ctx.workspace)+offset;
    };
    vendor::check<true>(cnnlSetQueue(handle_.get(),static_cast<cnrtQueue_t>(ctx.stream)) ==
                        CNNL_STATUS_SUCCESS,"cnnlSetQueue");
    vendor::check<true>(cnnlLayerNormBackward_v3(handle_.get(),norm_.get(),input_.get(),a.input.data(),1,
        input_.get(),a.grad_out.data(),params_.get(),a.weight->data(),stats_.get(),
        a.mean.data(),a.rstd.data(),ctx.workspace,scratch_,input_.get(),address(a.grad_input,x_),
        address(a.grad_weight,w_),address(a.grad_bias,b_)) == CNNL_STATUS_SUCCESS,"cnnlLayerNormBackward_v3");
  }
};
struct cambricon_cnnl_layer_norm_backward final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_layer_norm_backward::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.layer_norm_backward:")+Contract::hash;
  registry.add<Contract>({id,Contract::hash,supports,
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<Plan>(a);
      },device});
  registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_layer_norm_backward)
