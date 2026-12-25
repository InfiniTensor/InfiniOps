#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/avg_pool2d.h>
#include <infini/ops/contracts/max_pool2d.h>

#include "launch.h"
#include "../../cnnl/common/runtime.h"
#include <memory>
#include <limits>

#include <climits>
#include <type_traits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;

template <class Contract>
constexpr bool max_pool = std::is_same_v<Contract, contracts::MaxPool2d>;

template <class Contract>
class PoolPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    const auto &stride = attrs.stride.empty() ? attrs.kernel : attrs.stride;
    void *indices = nullptr;
    if constexpr (max_pool<Contract>) {
      if (args.indices) indices = const_cast<void *>(args.indices->data());
    }
    launch_vision_pool(args.input.data(), const_cast<void *>(args.out.data()), indices,
                      int(args.input.size(0) * args.input.size(1)),
                      args.input.size(2), args.input.size(3), args.out.size(2), args.out.size(3),
                      attrs.kernel[0], attrs.kernel[1], stride[0], stride[1],
                      attrs.padding[0], attrs.padding[1], max_pool<Contract> ? 0 : 1,
                      static_cast<cnrtQueue_t>(context.stream));
  }
};


struct PoolDescriptorDeleter {
  void operator()(cnnlPoolingDescriptor_t descriptor) const noexcept {
    if (descriptor) cnnlDestroyPoolingDescriptor(descriptor);
  }
};

void check_pool_status(cnnlStatus_t status, const char *operation) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string("CNNL pooling failed: ") + operation);
}

class CnnlMaxPool112Plan final : public sdk::Implementation<contracts::MaxPool2d> {
public:
  CnnlMaxPool112Plan(const contracts::MaxPool2d::Args &args)
      : handle_(cambricon::cnnl::create_handle<true>()) {
    int input_dims[] = {int(args.input.size(0)), int(args.input.size(1)), 112, 112};
    int output_dims[] = {int(args.out.size(0)), int(args.out.size(1)), 56, 56};
    cnnlTensorDescriptor_t input = nullptr, output = nullptr, indices = nullptr;
    check_pool_status(cnnlCreateTensorDescriptor(&input), "create input descriptor");
    input_.reset(input);
    check_pool_status(cnnlCreateTensorDescriptor(&output), "create output descriptor");
    output_.reset(output);
    check_pool_status(cnnlCreateTensorDescriptor(&indices), "create index descriptor");
    indices_.reset(indices);
    check_pool_status(cnnlSetTensorDescriptor(input, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4, input_dims),
                      "set input descriptor");
    check_pool_status(cnnlSetTensorDescriptor(output, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4, output_dims),
                      "set output descriptor");
    check_pool_status(cnnlSetTensorDescriptor(indices, CNNL_LAYOUT_NCHW, CNNL_DTYPE_INT64, 4, output_dims),
                      "set index descriptor");
    cnnlPoolingDescriptor_t pool = nullptr;
    check_pool_status(cnnlCreatePoolingDescriptor(&pool), "create pooling descriptor");
    pool_.reset(pool);
    check_pool_status(cnnlSetPooling2dDescriptor_v2(pool_.get(), CNNL_POOLING_MAX, CNNL_PROPAGATE_NAN,
                                                    3, 3, 1, 1, 1, 1, 2, 2, 1, 1, false),
                      "set pooling descriptor");
    check_pool_status(cnnlGetPoolingWithIndexWorkspaceSize_v2(handle_.get(), input, output, indices, &pool_bytes_),
                      "get workspace size");
    const auto output_count = static_cast<std::size_t>(args.out.numel());
    const auto max_size = std::numeric_limits<std::size_t>::max();
    if (output_count > max_size / sizeof(long long))
      throw std::overflow_error("CNNL pooling index workspace size overflow");
    index_bytes_ = output_count * sizeof(long long);
    if (pool_bytes_ > max_size - index_bytes_)
      throw std::overflow_error("CNNL pooling workspace size overflow");
  }
  std::size_t workspace_size_in_bytes() const override { return index_bytes_ + pool_bytes_; }
  void execute(const Context &ctx, const contracts::MaxPool2d::Args &args,
               const contracts::MaxPool2d::Attrs &) override {
    if (!ctx.workspace || ctx.workspace_size_in_bytes < workspace_size_in_bytes())
      throw std::runtime_error("CNNL pool workspace is too small");
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    check_pool_status(cnnlSetQueue(handle_.get(), queue), "set queue");
    auto *workspace = static_cast<char *>(ctx.workspace);
    check_pool_status(cnnlPoolingForwardWithIndex(handle_.get(), pool_.get(), nullptr,
          input_.get(), args.input.data(), nullptr, output_.get(), const_cast<void *>(args.out.data()),
          indices_.get(), workspace, workspace + index_bytes_, pool_bytes_), "forward with index");
    launch_pool_index_fix(args.input.data(), const_cast<void *>(args.out.data()), workspace,
          args.indices ? const_cast<void *>(args.indices->data()) : nullptr,
          int(args.out.numel()), queue);
  }
private:
  cambricon::cnnl::Handle handle_;
  cambricon::cnnl::Descriptor input_, output_, indices_;
  std::unique_ptr<std::remove_pointer_t<cnnlPoolingDescriptor_t>, PoolDescriptorDeleter> pool_;
  std::size_t pool_bytes_ = 0, index_bytes_ = 0;
};

template <class Contract>
Support qualify(const Context &context, const typename Contract::Args &args,
                const typename Contract::Attrs &attrs) {
  const auto &input = args.input;
  const auto &out = args.out;
  if (input.ndim() != 4 || input.dtype() != DataType::kFloat32 ||
      !input.IsContiguous() || !out.IsContiguous() || !input.numel() || !out.numel() ||
      input.numel() > INT_MAX || out.numel() > INT_MAX || attrs.ceil_mode ||
      input.size(2) * input.size(3) > 16384 || out.size(2) * out.size(3) > 4096)
    return Support::No("Cambricon pooling requires bounded contiguous FP32 NCHW and floor mode");
  if constexpr (max_pool<Contract>) {
    if ((args.indices && !args.indices->IsContiguous()) ||
        attrs.dilation[0] != 1 || attrs.dilation[1] != 1 ||
        attrs.kernel[0] > 7 || attrs.kernel[1] > 7)
      return Support::No("Cambricon max pool requires contiguous indices, dilation=1 and kernel <= 7");
  } else {
    if (out.size(2) != 1 || out.size(3) != 1 ||
        attrs.kernel[0] != input.size(2) || attrs.kernel[1] != input.size(3) ||
        attrs.padding[0] || attrs.padding[1] || attrs.divisor_override)
      return Support::No("Cambricon avg pool supports global average only");
  }
  int active = -1;
  if (cnrtGetDevice(&active) != cnrtSuccess || active != context.device.index())
    return Support::No("Cambricon pooling requires the current device");
  return Support::Yes();
}

template<class C> struct Windows final : sdk::Implementation<C> {
  static Support supports(const Context &ctx, const typename C::Args &a, const typename C::Attrs &v) {
    int active = -1;
    if (!ctx.stream || a.input.dtype() != DataType::kFloat32 ||
        a.out.numel() > 65536 || v.kernel[0] > 256 || v.kernel[1] > 256 ||
        cnrtGetDevice(&active) != cnrtSuccess || active != ctx.device.index())
      return Support::No("small FP32 windows on the active MLU only");
    return Support::Yes();
  }
  void execute(const Context &ctx, const typename C::Args &a, const typename C::Attrs &v) override {
    const auto &stride = v.stride.empty() ? v.kernel : v.stride;
    PoolWindow w{};
    w.h = a.input.size(-2);
    w.w = a.input.size(-1);
    w.oh = a.out.size(-2);
    w.ow = a.out.size(-1);
    w.channels = a.out.size(-3);
    w.count = a.out.numel();
    w.kh = v.kernel[0];
    w.kw = v.kernel[1];
    w.sh = stride[0];
    w.sw = stride[1];
    w.ph = v.padding[0];
    w.pw = v.padding[1];
    const auto set = [](long long *target, const Tensor &x) {
      for (std::size_t i = 0; i < x.ndim(); ++i) target[4 - x.ndim() + i] = x.stride(i);
    };
    set(w.x, a.input);
    set(w.y, a.out);
    void *indices = nullptr;
    if constexpr (max_pool<C>) {
      w.maximum = 1;
      w.dh = v.dilation[0];
      w.dw = v.dilation[1];
      if (a.indices) {
        set(w.idx, *a.indices);
        indices = const_cast<void *>(a.indices->data());
      }
    } else {
      w.dh = w.dw = 1;
      w.divisor = v.divisor_override.value_or(0);
      w.include = v.count_include_pad;
    }
    launch_windows(a.input.data(), const_cast<void *>(a.out.data()), indices, w,
                   static_cast<cnrtQueue_t>(ctx.stream));
  }
};

template <class Contract>
void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string(name) + Contract::hash;
  registry.add<Contract>({id, Contract::hash, qualify<Contract>,
    [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &attrs) -> std::unique_ptr<sdk::Kernel<Contract>> {
      if constexpr (max_pool<Contract>) {
        const auto &st = attrs.stride.empty() ? attrs.kernel : attrs.stride;
        if (args.input.size(2) == 112 && args.input.size(3) == 112 &&
            args.out.size(2) == 56 && args.out.size(3) == 56 &&
            attrs.kernel[0] == 3 && attrs.kernel[1] == 3 && st[0] == 2 && st[1] == 2 &&
            attrs.padding[0] == 1 && attrs.padding[1] == 1)
          return std::make_unique<CnnlMaxPool112Plan>(args);
      }
      return std::make_unique<PoolPlan<Contract>>();
    }, device});
  auto windows = sdk::source::make_provider<Windows<Contract>>(id + ".windows");
  windows.device = device;
  registry.add_domain(std::move(windows));
  registry.set_default<Contract>(device, id);
}

struct cambricon_bang_vision_pooling final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_vision_pooling::publish(sdk::Registry &registry) {
  add<contracts::MaxPool2d>(registry, "cambricon.bang.max_pool2d:");
  add<contracts::AvgPool2d>(registry, "cambricon.bang.avg_pool2d:");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_vision_pooling)
