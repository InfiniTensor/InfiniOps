#include <infini/ops/contracts/sum.h>
#include <mcdnn/mcdnn.h>
#include <mcr/mc_runtime.h>
#include <climits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::Sum;
constexpr auto device = Device::Type::kMetax;

void check(mcdnnStatus_t status) {
  if (status != MCDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string("mcdnn Sum: ") + mcdnnGetErrorString(status));
}

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto &x = args.input, &y = args.out;
  const bool axis0_shape = attrs.keepdim
      ? y.ndim() == 2 && y.size(0) == 1 && x.ndim() == 2 && y.size(1) == x.size(1)
      : y.ndim() == 1 && x.ndim() == 2 && y.size(0) == x.size(1);
  const bool axis0 = x.ndim() == 2 && attrs.dim && attrs.dim->size() == 1 &&
                     (*attrs.dim)[0] == 0 && axis0_shape;
  const bool last_shape = x.ndim() == 3 &&
      (attrs.keepdim ? y.ndim() == 3 && y.size(0) == x.size(0) && y.size(1) == x.size(1) && y.size(2) == 1
                     : y.ndim() == 2 && y.size(0) == x.size(0) && y.size(1) == x.size(1));
  const bool last = x.ndim() == 3 && attrs.dim && attrs.dim->size() == 1 &&
                    ((*attrs.dim)[0] == 2 || (*attrs.dim)[0] == -1) && last_shape;
  if ((!axis0 && !last) || !x.numel() || x.numel() > INT_MAX ||
      !x.IsContiguous() || !y.IsContiguous() || x.dtype() != y.dtype() ||
      (x.dtype() != DataType::kFloat32 && x.dtype() != DataType::kFloat16 &&
       x.dtype() != DataType::kBFloat16) || x.device() != y.device() ||
      (x.data() && y.data() && x.data() == y.data()))
    return Support::No("MetaX Sum requires positive contiguous rank2 axis=0 or rank3 last-axis and disjoint floating output");
  int current = -1;
  if (mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
    return Support::No("MetaX Sum requires active tensor device");
  return Support::Yes();
}

class SumPlan final : public sdk::Kernel<Contract> {
  mcdnnHandle_t handle_{};
  mcdnnTensorDescriptor_t input_{}, output_{};
  mcdnnReduceTensorDescriptor_t reduction_{};
  std::size_t workspace_{};
  void destroy() noexcept {
    if (reduction_) mcdnnDestroyReduceTensorDescriptor(reduction_);
    if (output_) mcdnnDestroyTensorDescriptor(output_);
    if (input_) mcdnnDestroyTensorDescriptor(input_);
    if (handle_) mcdnnDestroy(handle_);
  }
public:
  SumPlan(const Context &ctx, const Contract::Args &args) {
    try {
      check(mcdnnCreate(&handle_));
      check(mcdnnSetStream(handle_, static_cast<mcStream_t>(ctx.stream)));
      check(mcdnnCreateTensorDescriptor(&input_));
      check(mcdnnCreateTensorDescriptor(&output_));
      check(mcdnnCreateReduceTensorDescriptor(&reduction_));
      auto dtype = args.input.dtype() == DataType::kFloat32 ? MCDNN_DATA_FLOAT :
                   args.input.dtype() == DataType::kFloat16 ? MCDNN_DATA_HALF : MCDNN_DATA_BFLOAT16;
      const bool last = args.input.ndim() == 3;
      int rows = last ? int(args.input.size(0) * args.input.size(1)) : int(args.input.size(0));
      int columns = last ? int(args.input.size(2)) : int(args.input.size(1));
      int in_dims[] = {rows, columns, 1, 1}, out_dims[] = {last ? rows : 1, last ? 1 : columns, 1, 1};
      int in_strides[] = {columns, 1, 1, 1};
      int out_strides[] = {last ? 1 : columns, 1, 1, 1};
      check(mcdnnSetTensorNdDescriptor(input_, dtype, 4, in_dims, in_strides));
      check(mcdnnSetTensorNdDescriptor(output_, dtype, 4, out_dims, out_strides));
      check(mcdnnSetReduceTensorDescriptor(reduction_, MCDNN_REDUCE_TENSOR_ADD,
          MCDNN_DATA_FLOAT, MCDNN_PROPAGATE_NAN, MCDNN_REDUCE_TENSOR_NO_INDICES, MCDNN_32BIT_INDICES));
      check(mcdnnGetReductionWorkspaceSize(handle_, reduction_, input_, output_, &workspace_));
    } catch (...) { destroy(); throw; }
  }
  ~SumPlan() override { destroy(); }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    check(mcdnnSetStream(handle_, static_cast<mcStream_t>(ctx.stream)));
    float alpha = 1, beta = 0;
    auto status = mcdnnReduceTensor(handle_, reduction_, nullptr, 0, ctx.workspace,
        ctx.workspace_size_in_bytes, &alpha, input_, args.input.data(), &beta, output_,
        const_cast<void *>(args.out.data()));
    // The documented descriptor lifetime is unspecified; keep it until completion.
    auto sync = mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream));
    if (sync != mcSuccess) throw std::runtime_error(mcGetErrorString(sync));
    check(status);
  }
};

void register_sum(sdk::Registry &registry) {
  const auto id = std::string("metax.mcdnn.sum:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<SumPlan>(ctx, args);
    }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_sum, register_sum)
