#include <infini/ops/contracts/masked_fill_scalar.h>
#include "../common/runtime.h"
#include "../common/workspace.h"
#ifdef INFINIOPS_MASKED_ZERO_ROWS
#include "zero_rows.h"
#endif

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using Contract = contracts::MaskedFillScalar;
constexpr auto device = Device::Type::kCambricon;

#ifdef INFINIOPS_MASKED_ZERO_ROWS
// A row may have trailing storage padding. Require one linear pitch for all
// outer axes and one mask byte per row, never a mask shared across heads.
bool bf16_rows(const Contract::Args &a, double value) {
  const auto rank = a.out.ndim();
  if (rank != 3 || a.mask.ndim() != rank || a.out.dtype() != DataType::kBFloat16 ||
      !((value == 0 && !std::signbit(value)) || (std::isinf(value) && value < 0)))
    return false;
  const auto rows = a.out.size(1);
  if (a.out.size(0) != 1 || rows < 512 || rows > 1153 || a.out.size(2) != 4096 ||
      a.input.shape() != a.out.shape() || a.input.stride(2) != 1 || a.out.stride(2) != 1 ||
      a.mask.size(1) != rows || a.mask.stride(1) != 1 ||
      (a.mask.size(2) != 1 && a.mask.stride(2) != 0))
    return false;
  for (const auto *t : {&a.input, &a.out})
    if (t->stride(1) < 4096 || t->stride(1) > 8192) return false;
  return true;
}
#endif

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (ctx.device.type() != device || !ctx.stream || a.input.device() != ctx.device ||
      a.mask.device() != ctx.device || a.out.device() != ctx.device)
    return Support::No("CNNL MaskedFill requires an explicit stream on its device");
  if ((a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kBFloat16) ||
      a.out.ndim() > CNNL_DIM_MAX ||
      a.out.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("CNNL MaskedFill requires dense FP32/BF16 output within CNNL rank and size limits");
  if (!a.out.IsContiguous()
#ifdef INFINIOPS_MASKED_ZERO_ROWS
      && !bf16_rows(a, attrs.value)
#endif
  ) return Support::No("MaskedFill requires dense output or supported pitched rows");
  for (const auto *t : {&a.input, &a.mask}) {
    std::size_t bytes = 0;
    if (!rules::unary_detail::byte_span(*t,bytes) || bytes > std::numeric_limits<int>::max())
      return Support::No("CNNL MaskedFill input span exceeds int32 range");
  }
  // Normalize expanded views to broadcast dimensions. CNNL needs at least
  // one operand to explicitly determine every non-singleton output extent.
  for (std::size_t k = 0; k < a.out.ndim(); ++k) {
    const auto expands = [k](const Tensor &t) {
      return k >= t.ndim() || t.size(t.ndim()-1-k) == 1 || !t.stride(t.ndim()-1-k);
    };
    if (a.out.size(a.out.ndim()-1-k) > 1 && expands(a.input) && expands(a.mask))
      return Support::No("CNNL MaskedFill cannot infer an axis expanded in both inputs");
  }
  if (std::isfinite(attrs.value) && std::abs(attrs.value) > std::numeric_limits<float>::max())
    return Support::No("CNNL MaskedFill scalar is outside FP32 range");
  int ordinal = -1;
  vendor::check<true>(cnrtGetDevice(&ordinal) == cnrtSuccess, "cnrtGetDevice");
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("CNNL MaskedFill requires its owning current device");
  return Support::Yes();
}

vendor::Descriptor descriptor(const Tensor &t) {
  // CNNL represents scalars as one-element vectors. Canonicalize singleton
  // strides as they carry no information for a dense operand.
  std::array<int64_t, CNNL_DIM_MAX> dims{1}, strides{1};
  int64_t span = 1;
  for (auto i = t.ndim(); i-- > 0;) {
    dims[i] = t.stride(i) == 0 ? 1 : static_cast<int64_t>(t.size(i));
    strides[i] = dims[i] == 1 ? span : static_cast<int64_t>(t.stride(i));
    span *= dims[i];
  }
  return vendor::create_descriptor<true>(t.dtype(), t.ndim() ? static_cast<int>(t.ndim()) : 1,
                                          dims.data(), strides.data());
}

std::uint16_t as_bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

#ifdef INFINIOPS_MASKED_ZERO_ROWS
bool packed_row_mask(const Contract::Args &a, double value) {
  const auto rank = a.out.ndim();
  if (a.out.dtype() != DataType::kFloat32 || value != 0 || std::signbit(value) ||
      rank < 2 || a.mask.ndim() != rank || a.out.size(rank - 1) != 4096 ||
      a.input.shape() != a.out.shape() || a.input.strides() != a.out.strides() ||
      (a.mask.size(rank - 1) != 1 && a.mask.stride(rank - 1) != 0))
    return false;
  // Every logical row has one byte, even for an expanded last axis.
  std::ptrdiff_t step = 1;
  for (auto i = rank - 1; i-- > 0;) {
    if (a.mask.size(i) != a.out.size(i) || (a.out.size(i) > 1 && a.mask.stride(i) != step))
      return false;
    step *= a.out.size(i);
  }
  return true;
}
#endif

class MaskedFill final : public sdk::Implementation<Contract> {
public:
  MaskedFill(const Contract::Args &a, const Contract::Attrs &attrs)
      : value_(static_cast<float>(attrs.value)), narrow_(as_bf16(value_)) {
    if (!a.out.numel()) return;
#ifdef INFINIOPS_MASKED_ZERO_ROWS
    bf16_rows_ = bf16_rows(a, attrs.value);
    if (bf16_rows_) return;
#endif
    handle_ = vendor::create_handle<true>();
    input_ = descriptor(a.input);
    mask_ = descriptor(a.mask);
    output_ = descriptor(a.out);
    // CNNL_MASKED_FILL_HOST requires a rank-zero host descriptor. The
    // pointer mode must be selected before setting a zero-dimensional shape.
    cnnlTensorDescriptor_t raw = nullptr;
    const auto status = cnnlCreateTensorDescriptor(&raw);
    vendor::check<true>(status == CNNL_STATUS_SUCCESS && raw, "cnnlCreateTensorDescriptor");
    scalar_.reset(raw);
    vendor::check<true>(cnnlSetTensorDescriptorPointerMode(scalar_.get(), CNNL_POINTER_MODE_HOST) ==
                        CNNL_STATUS_SUCCESS, "cnnlSetTensorDescriptorPointerMode");
    vendor::check<true>(cnnlSetTensorDescriptor_v2(scalar_.get(), CNNL_LAYOUT_ARRAY, vendor::data_type(a.input.dtype()),
                        0, nullptr) == CNNL_STATUS_SUCCESS, "cnnlSetTensorDescriptor_v2");
    vendor::check<true>(cnnlGetMaskedWorkspaceSize(handle_.get(), CNNL_MASKED_FILL_HOST,
        input_.get(), mask_.get(), scalar_.get(), output_.get(), &scratch_) == CNNL_STATUS_SUCCESS,
        "cnnlGetMaskedWorkspaceSize");

#ifdef INFINIOPS_MASKED_ZERO_ROWS
    if (packed_row_mask(a, attrs.value)) {
      // The alias decision belongs to execute. A disjoint rebind still
      // needs CNNL scratch but neither binding needs a staged output.
      rows_ = static_cast<int>(a.out.numel() / 4096);
      total_ = scratch_;
      return;
    }
#endif
    // A plan may be rebound from distinct storage to an exact input alias.
    // CNNL does not promise in-place safety. Reserve stream-owned staging.
    constexpr std::size_t alignment = 256;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (scratch_ > limit - (alignment - 1)) throw std::overflow_error("CNNL MaskedFill scratch");
    offset_ = (scratch_ + alignment - 1) & ~(alignment - 1);
    if (a.out.numel() > (limit - offset_) / a.out.element_size())
      throw std::overflow_error("CNNL MaskedFill output");
    total_ = offset_ + a.out.numel() * a.out.element_size();
  }

  std::size_t workspace_size_in_bytes() const override { return total_; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (!a.out.numel()) return;
    vendor::check_workspace(ctx, total_, {&a.input, &a.mask, &a.out});
    auto stream = static_cast<cnrtQueue_t>(ctx.stream);
    auto *out = const_cast<void *>(a.out.data());
    const bool alias = out == a.input.data();
#ifdef INFINIOPS_MASKED_ZERO_ROWS
    if (bf16_rows_) {
      cambricon::masked_bf16_rows(out, a.input.data(), a.mask.data(), a.out.size(1),
                                  a.input.stride(1), a.out.stride(1), narrow_, stream);
      return;
    }
    if (rows_ && alias) {
      cambricon::masked_zero_rows(out, a.mask.data(), rows_, stream);
      return;
    }
#endif
    vendor::check<true>(cnnlSetQueue(handle_.get(), stream) == CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    auto *target = alias ? static_cast<char *>(ctx.workspace) + offset_ : out;
    const void *scalar = a.input.dtype() == DataType::kBFloat16 ?
        static_cast<const void *>(&narrow_) : static_cast<const void *>(&value_);
    vendor::check<true>(cnnlMasked_v5(handle_.get(), CNNL_MASKED_FILL_HOST, input_.get(),
        a.input.data(), mask_.get(), a.mask.data(), scalar_.get(), scalar,
        scratch_ ? ctx.workspace : nullptr, scratch_, output_.get(), target, nullptr) ==
        CNNL_STATUS_SUCCESS, "cnnlMasked_v5");
    if (alias)
      vendor::check<true>(cnrtMemcpyAsync(out, target, total_ - offset_, stream, cnrtMemcpyDevToDev) ==
                          cnrtSuccess, "CNNL MaskedFill copy back");
  }

private:
#ifdef INFINIOPS_MASKED_ZERO_ROWS
  bool bf16_rows_ = false;
  int rows_ = 0;
#endif
  const float value_;
  const std::uint16_t narrow_;
  vendor::Handle handle_;
  vendor::Descriptor input_, mask_, scalar_, output_;
  std::size_t scratch_ = 0, offset_ = 0, total_ = 0;
};

struct cambricon_cnnl_masked_fill_scalar final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_masked_fill_scalar::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.masked_fill_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<MaskedFill>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_masked_fill_scalar)
