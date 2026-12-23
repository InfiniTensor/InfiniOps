#include <infini/ops/contracts/cast.h>
#include <infini/ops/detail/dtype.h>

#include "../../../common/runtime.h"

#include <limits>
#include <optional>

namespace {
using namespace infini::ops;
using namespace cambricon;
using Contract = contracts::Cast;
constexpr auto device = Device::Type::kCambricon;
using Type = DataType;

struct Conversion {
  Type input;
  Type output;
  cnnlCastDataType_t mode;
};

constexpr Conversion conversions[] = {
    {Type::kInt64, Type::kFloat32, CNNL_CAST_INT64_TO_FLOAT},
    {Type::kInt32, Type::kFloat32, CNNL_CAST_INT32_TO_FLOAT},
    {Type::kFloat32, Type::kFloat16, CNNL_CAST_FLOAT_TO_HALF},
    {Type::kFloat32, Type::kBFloat16, CNNL_CAST_FLOAT_TO_BFLOAT16},
    {Type::kFloat16, Type::kFloat32, CNNL_CAST_HALF_TO_FLOAT},
    {Type::kFloat16, Type::kBFloat16, CNNL_CAST_HALF_TO_BFLOAT16},
    {Type::kBFloat16, Type::kFloat32, CNNL_CAST_BFLOAT16_TO_FLOAT},
    {Type::kBFloat16, Type::kFloat16, CNNL_CAST_BFLOAT16_TO_HALF},
    {Type::kInt32, Type::kInt64, CNNL_CAST_INT32_TO_INT64},
    {Type::kInt64, Type::kInt32, CNNL_CAST_INT64_TO_INT32},
};

std::optional<cnnlCastDataType_t> select_conversion(const Contract::Args &args) {
  const auto from = args.input.dtype(), to = args.out.dtype();
  if (::infini::ops::detail::is_boolean_dtype(from)) {
    switch (to) {
    case Type::kInt64: return CNNL_CAST_BOOL_TO_INT64;
    case Type::kInt32: return CNNL_CAST_BOOL_TO_INT32;
    case Type::kFloat32: return CNNL_CAST_BOOL_TO_FLOAT;
    default: return std::nullopt;
    }
  }
  if (::infini::ops::detail::is_boolean_dtype(to)) {
    switch (from) {
    case Type::kInt64: return CNNL_CAST_INT64_TO_BOOL;
    case Type::kInt32: return CNNL_CAST_INT32_TO_BOOL;
    default: return std::nullopt;
    }
  }
  for (auto entry : conversions)
    if (entry.input == args.input.dtype() && entry.output == args.out.dtype()) return entry.mode;
  return std::nullopt;
}

class CastKernel final : public sdk::Implementation<Contract> {
public:
  explicit CastKernel(const Contract::Args &args)
      : mode_(select_conversion(args).value()) {
    if (!args.out.numel()) return;
    const auto length = static_cast<std::int64_t>(args.out.numel());
    const std::int64_t stride = 1;
    handle_ = cnnl::create_handle<true>();
    input_ = cnnl::create_descriptor<true>(args.input.dtype(), 1, &length, &stride);
    output_ = cnnl::create_descriptor<true>(args.out.dtype(), 1, &length, &stride);
  }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    cnnl::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) ==
                      CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    cnnl::check<true>(cnnlCastDataType(handle_.get(), input_.get(), args.input.data(), mode_,
                                    output_.get(), const_cast<void *>(args.out.data())) ==
                      CNNL_STATUS_SUCCESS, "cnnlCastDataType");
  }

private:
  cnnl::Handle handle_;
  cnnl::Descriptor input_, output_;
  cnnlCastDataType_t mode_;
};

void register_cast(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.cast:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        if (!select_conversion(args) || !args.input.IsContiguous() || !args.out.IsContiguous() ||
            args.out.numel() > std::numeric_limits<int>::max())
          return Support::No("CNNL Cast requires a supported dtype pair and contiguous tensors");
        int ordinal = -1;
        if (cnrtGetDevice(&ordinal) != cnrtSuccess || ordinal != ctx.device.index())
          return Support::No("CNNL Cast requires its owning device");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CastKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_cast, register_cast)
