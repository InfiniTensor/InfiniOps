#include <infini/ops/contracts/sum.h>
#ifdef INFINIOPS_CAMBRICON_ONLINE_TILED_SUM
#include <infini/ops/online.h>
#endif
#include "../common/runtime.h"
#include "../common/workspace.h"
#ifdef INFINIOPS_CAMBRICON_SMALL_AXIS_SUM
#include "small_axis.h"
#include "columns.h"
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace cambricon;
using Contract = contracts::Sum;
constexpr auto device = Device::Type::kCambricon;

bool single_axis(const Tensor &input, const Contract::Attrs &attrs, std::size_t &axis) {
  return attrs.dim && attrs.dim->size() == 1 &&
         rules::reduction_detail::axis_index(input, attrs.dim->front(), axis);
}

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  const auto &x = a.input;
  if (ctx.device.type() != device || x.device() != ctx.device || a.out.device() != ctx.device ||
      !ctx.stream)
    return Support::No("CNNL Sum requires an explicit stream on its device");
  std::size_t axis = 0, elements = 0;
  if (!single_axis(x, attrs, axis))
    return Support::No("CNNL Sum requires one reduction axis");
  if ((x.dtype() != DataType::kFloat32 && x.dtype() != DataType::kBFloat16) ||
      !rules::unary_detail::element_count(x, elements) || !elements ||
      elements > INT_MAX || !a.out.IsContiguous())
    return Support::No("CNNL Sum requires nonempty FP32/BF16, contiguous output and int32 indexing");
  if (!x.IsContiguous()) {
    std::size_t span = 0;
    if (x.ndim() > CNNL_DIM_MAX || !rules::unary_detail::nonoverlapping(x) ||
        !rules::unary_detail::byte_span(x, span) || span / x.element_size() > INT_MAX)
      return Support::No("CNNL Sum requires nonoverlapping input within CNNL rank and index limits");
  }
  int ordinal = -1;
  cnnl::check<true>(cnrtGetDevice(&ordinal) == cnrtSuccess, "cnrtGetDevice");
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("CNNL Sum requires its owning current device");
  return Support::Yes();
}

#ifdef INFINIOPS_CAMBRICON_STRIDED_REDUCE
// Qualify a transposed matrix, optionally with a singleton batch.
// Gapped views can take a much slower CNNL path. The 4096x1152 BF16
// projection already has a zero-workspace kernel in the default provider.
Support supports_strided(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  auto eligible = supports(ctx, a, attrs);
  if (!eligible) return eligible;
  const auto &x = a.input;
  std::size_t axis = 0;
  if (!single_axis(x, attrs, axis) ||
      !(x.ndim() == 2 || (x.ndim() == 3 && x.size(0) == 1)))
    return Support::No("CNNL strided Sum requires a matrix or a singleton matrix batch");
  const auto row = x.ndim() - 2;
  const auto rows = x.size(row), cols = x.size(row + 1);
  const bool bias = x.dtype() == DataType::kBFloat16 && axis == row &&
                    ((cols == 1024 && (rows == 256 || rows == 330 || rows == 577)) ||
                     (rows == 4096 && cols == 4304));
  const bool last = x.dtype() == DataType::kFloat32 && axis == row + 1 && rows == 256 &&
                    (cols == 1024 || cols == 1152);
  // The dense CNNL tree changes for 2048 and 4304 columns. Do not
  // extend the tiled kernel to them, even when the geometry fits.
  const auto pitch = x.stride(row + 1);
  const bool tiled = x.dtype() == DataType::kBFloat16 && axis == row && rows == 4096 &&
                     (cols == 1024 || cols == 1152) &&
                     !(cols == 1152 && pitch == 4096 && x.ndim() == 2) &&
                     (pitch == 4096 || pitch == 4097 || pitch == 4160);
  if (x.stride(row) != 1 ||
      (!tiled && ((!bias && !last) || pitch != static_cast<std::int64_t>(rows))))
    return Support::No("strided Sum requires a qualified transpose");

  int major = 0, minor = 0, patch = 0;
  cnnlGetLibVersion(&major, &minor, &patch);
  int isa = 0;
  if (major != 2 || minor != 2 || patch != 14 ||
      cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, ctx.device.index()) != cnrtSuccess ||
      isa != 592)
    return Support::No("CNNL strided Sum requires CNNL 2.2.14 on mtp_592");
  if (tiled) {
#ifdef INFINIOPS_CAMBRICON_SMALL_AXIS_SUM
    cnrtDeviceProp_t prop{};
    if (cnrtGetDeviceProperties(&prop, ctx.device.index()) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0)
      return Support::No("BANG strided bias Sum requires MLU590-M9D");
#else
    return Support::No("4096-row strided bias Sum requires the BANG kernel");
#endif
  }
  return Support::Yes();
}
#endif

#ifdef INFINIOPS_CAMBRICON_ONLINE_TILED_SUM
Support supports_tiled(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  // A direct CNNL reduction is an explicit variant only. Qualify exactly
  // the zero-workspace BANG branch with the verified dense reduction tree.
  const auto &x = a.input;
  if (x.dtype() != DataType::kBFloat16 || x.ndim() < 2 ||
      x.size(x.ndim() - 2) != 4096 ||
      (x.size(x.ndim() - 1) != 1024 && x.size(x.ndim() - 1) != 1152))
    return Support::No("online Sum requires the tiled bias reduction");
  if (!ctx.acquire_workspace || ctx.workspace || ctx.workspace_size_in_bytes)
    return Support::No("online Sum requires allocator-backed default scratch");
  if (!x.data() || !a.out.data() || reinterpret_cast<std::uintptr_t>(x.data()) % 2 ||
      reinterpret_cast<std::uintptr_t>(a.out.data()) % 2)
    return Support::No("online Sum requires BF16-aligned bindings");
  auto eligible = supports_strided(ctx, a, attrs);
  if (!eligible) return eligible;
  namespace rt = infini::rt::runtime;
  const auto owner = rt::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream));
  if (!owner.valid() || owner.scope != rt::GraphContext::Scope::Native || owner.device != ctx.device)
    return Support::No("online Sum requires a queue owned by the active MLU context");
  return Support::Yes();
}
#endif

struct ReduceDeleter {
  void operator()(cnnlReduceDescriptor_t desc) const noexcept { (void)cnnlDestroyReduceDescriptor(desc); }
};

class SumKernel final : public sdk::Implementation<Contract> {
public:
  SumKernel(const Contract::Args &a, const Contract::Attrs &attrs, bool strided_reduce = false) {
    std::size_t dim = 0;
    if (!single_axis(a.input, attrs, dim))
      throw std::invalid_argument("CNNL Sum requires one reduction axis");

    // Reduce dense data as [prefix, axis, suffix]. The output descriptor
    // works for both keepdim values since the reduced extent becomes one.
    std::int64_t outer = 1;
    for (std::size_t i = 0; i < dim; ++i) outer *= a.input.size(i);
    const std::int64_t extent = a.input.size(dim);
    const auto inner = static_cast<std::int64_t>(a.out.numel()) / outer;
#ifdef INFINIOPS_CAMBRICON_SMALL_AXIS_SUM
#ifdef INFINIOPS_CAMBRICON_STRIDED_REDUCE
    if (strided_reduce && extent == 4096 && (inner == 1024 || inner == 1152)) {
      bias_cols_ = int(inner);
      bias_pitch_ = int(a.input.stride(dim + 1));
      return;
    }
#endif
    // Only this CNNL revision and geometry have a verified BF16 tree.
    const bool transpose = dim == 0 && a.input.ndim() == 2 && extent == 4096 && inner == 1152 &&
                           a.input.dtype() == DataType::kBFloat16 &&
                           a.input.stride(0) == 1 && a.input.stride(1) == 4096;
    // Only the contiguous [T,C] and [1,T,C] outer reductions have
    // qualified FP32 trees. Keep the original CNNL path on smaller devices.
    const bool columns = a.input.dtype() == DataType::kFloat32 && a.input.IsContiguous() &&
                         outer == 1 && dim + 2 == a.input.ndim() && dim <= 1 &&
                         ColumnSum::supports(int(extent), int(inner));
    if (columns || transpose) {
      const auto device_index = a.input.device().index();
      int cores = 0, clusters = 0, max_union = 0, isa = 0;
      if (cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, device_index) == cnrtSuccess &&
          cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, device_index) == cnrtSuccess &&
          cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, device_index) == cnrtSuccess &&
          cnrtDeviceGetAttribute(&max_union, cnrtAttrMaxClusterCountPerUnionTask, device_index) ==
              cnrtSuccess &&
          isa == 592 && cores == 4 && clusters == 8 && max_union >= 8) {
        if (columns) {
          columns_ = {int(extent), int(inner)};
          if (inner == 1152) total_ = 8 * inner * sizeof(float);
          return;
        }
        int major = 0, minor = 0, patch = 0;
        cnnlGetLibVersion(&major, &minor, &patch);
        cnrtDeviceProp_t prop{};
        if (major == 2 && minor == 2 && patch == 14 &&
            cnrtGetDeviceProperties(&prop, device_index) == cnrtSuccess &&
            std::strcmp(prop.name, "MLU590-M9D") == 0) {
          transpose_ = true;
          return;
        }
      }
    }
    // Restrict vector DMA to complete lanes and the tested reduction trees.
    const bool planes = ((outer == 4 && extent == 2) || (outer == 2 && extent == 4)) &&
                        inner >= 4096 && inner <= SmallAxis::max_inner && inner % 256 == 0;
    const bool four_heads = a.input.dtype() == DataType::kBFloat16 && a.input.ndim() == 5 &&
                            dim == 2 && a.input.size(0) == 1 && outer == 4 && extent == 4 &&
                            a.input.size(4) == 128 && inner >= 32768 && inner <= SmallAxis::max_inner / 2;
    const bool triples = extent == 3 && inner == 128 && outer >= 256 && outer <= SmallAxis::max_rows &&
                         outer % 16 == 0;
    const bool long_triples = a.input.dtype() == DataType::kBFloat16 && a.input.ndim() == 5 &&
                              dim == 3 && a.input.size(0) == 1 && a.input.size(2) == 16 &&
                              extent == 3 && inner == 128 && outer > SmallAxis::max_rows &&
                              outer <= SmallAxis::max_long_rows;
    if (a.input.IsContiguous() && (planes || four_heads || triples || long_triples)) {
      small_ = {int(outer), int(extent), int(inner), a.input.dtype() == DataType::kBFloat16};
      return;
    }
    // K gradients have the token and channel dimensions transposed.
    // V gradients are contiguous; BF16 V already has a dedicated path.
    if (dim == 2 && a.input.ndim() == 5 && a.input.size(0) == 1 && outer == 4 &&
        extent == 4 && a.input.size(4) == 128 &&
        a.input.size(3) >= 256 && a.input.size(3) <= SmallAxis::max_attention_tokens) {
      const bool key = a.input.stride(1) == 4 * inner && a.input.stride(2) == inner &&
                       a.input.stride(3) == 1 && a.input.stride(4) == inner / 128;
      const bool bf16 = a.input.dtype() == DataType::kBFloat16;
      int isa = 0;
      if ((key || (!bf16 && a.input.IsContiguous())) &&
          cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, a.input.device().index()) == cnrtSuccess &&
          isa == 592) {
        small_ = {4, 4, int(inner), bf16, key};
        return;
      }
    }
#endif
    const std::int64_t input_dims[] = {outer, extent, inner};
    const std::int64_t output_dims[] = {outer, 1, inner};
    // Keep the logical reduction axis. Treating storage as a dense
    // matrix with the other axis would change the reduction tree.
    std::int64_t input_strides[] = {extent * inner, inner, 1};
    if (strided_reduce) {
      if (inner == 1) {
        input_strides[0] = 1;
        input_strides[1] = outer;
      } else {
        input_strides[1] = 1;
        input_strides[2] = extent;
      }
    }
    const std::int64_t output_strides[] = {inner, inner, 1};

    // Preserve the matrix descriptors for leading/trailing reductions.
    const int start = dim == 0 ? 1 : 0;
    const int rank = dim == 0 || dim + 1 == a.input.ndim() ? 2 : 3;
    handle_ = cnnl::create_handle<true>();
    input_ = cnnl::create_descriptor<true>(a.input.dtype(), rank, input_dims + start,
                                           input_strides + start);
    output_ = cnnl::create_descriptor<true>(a.out.dtype(), rank, output_dims + start,
                                            output_strides + start);
    cnnlReduceDescriptor_t raw = nullptr;
    const auto status = cnnlCreateReduceDescriptor(&raw);
    cnnl::check<true>(status == CNNL_STATUS_SUCCESS && raw, "cnnlCreateReduceDescriptor");
    reduce_.reset(raw);
    int axis = 1 - start;
    cnnl::check<true>(cnnlSetReduceDescriptor_v2(reduce_.get(), &axis, 1, CNNL_REDUCE_ADD,
        CNNL_DTYPE_FLOAT, CNNL_PROPAGATE_NAN, CNNL_REDUCE_NO_INDICES, CNNL_32BIT_INDICES, 0) ==
        CNNL_STATUS_SUCCESS, "cnnlSetReduceDescriptor_v2");
    cnnl::check<true>(cnnlGetReduceOpWorkspaceSize_v2(handle_.get(), input_.get(), output_.get(),
        nullptr, reduce_.get(), &reduce_bytes_) == CNNL_STATUS_SUCCESS, "cnnlGetReduceOpWorkspaceSize_v2");
    total_ = reduce_bytes_;
    if (!strided_reduce && !a.input.IsContiguous()) prepare_copy(a.input);
  }

  std::size_t workspace_size_in_bytes() const override { return total_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    cnnl::check_workspace(ctx, total_, {&a.input, &a.out});
#ifdef INFINIOPS_CAMBRICON_SMALL_AXIS_SUM
#ifdef INFINIOPS_CAMBRICON_STRIDED_REDUCE
    if (bias_cols_) {
      launch_strided_bias(static_cast<cnrtQueue_t>(ctx.stream), a.input.data(),
                          const_cast<void *>(a.out.data()), bias_cols_, bias_pitch_);
      return;
    }
#endif
    if (transpose_) {
      launch_transposed_sum(static_cast<cnrtQueue_t>(ctx.stream), a.input.data(),
                            const_cast<void *>(a.out.data()));
      return;
    }
    if (columns_.cols) {
      launch_column_sum(static_cast<cnrtQueue_t>(ctx.stream), a.input.data(),
                        const_cast<void *>(a.out.data()), ctx.workspace, columns_);
      return;
    }
    if (small_.width) {
      launch_small_axis_sum(static_cast<cnrtQueue_t>(ctx.stream), a.input.data(),
                            const_cast<void *>(a.out.data()), small_);
      return;
    }
#endif
    cnnl::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) ==
                      CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    const void *source = a.input.data();
    if (strided_) {
      auto *dense = static_cast<char *>(ctx.workspace) + offset_;
      cnnl::check<true>(cnnlCopy_v2(handle_.get(), strided_.get(), source, packed_.get(), dense,
          copy_bytes_ ? ctx.workspace : nullptr, copy_bytes_) == CNNL_STATUS_SUCCESS, "cnnlCopy_v2");
      source = dense;
    }
    cnnl::check<true>(cnnlReduce_v2(handle_.get(), reduce_.get(), input_.get(), source, nullptr,
        nullptr, reduce_bytes_ ? ctx.workspace : nullptr, reduce_bytes_, output_.get(),
        const_cast<void *>(a.out.data()), nullptr, nullptr) == CNNL_STATUS_SUCCESS, "cnnlReduce_v2");
  }

private:
  void prepare_copy(const Tensor &x) {
    // Copy with the original rank: a permuted prefix/suffix need not be collapsible.
    std::array<std::int64_t, CNNL_DIM_MAX> shape{}, strides{}, packed{};
    std::int64_t count = 1;
    for (auto i = x.ndim(); i-- > 0;) {
      shape[i] = static_cast<std::int64_t>(x.size(i));
      packed[i] = count;
      strides[i] = shape[i] == 1 ? packed[i] : x.stride(i);
      count *= shape[i];
    }
    const auto rank = static_cast<int>(x.ndim());
    strided_ = cnnl::create_descriptor<true>(x.dtype(), rank, shape.data(), strides.data());
    packed_ = cnnl::create_descriptor<true>(x.dtype(), rank, shape.data(), packed.data());
    cnnl::check<true>(cnnlGetCopyWorkspaceSize(handle_.get(), strided_.get(), packed_.get(),
        &copy_bytes_) == CNNL_STATUS_SUCCESS, "cnnlGetCopyWorkspaceSize");

    // Both operations use one queue. Reuse scratch after Copy, retaining the
    // disjoint packed input until Reduce completes on the caller's workspace.
    constexpr std::size_t alignment = 256;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const auto scratch = std::max(copy_bytes_, reduce_bytes_);
    if (scratch > limit - (alignment - 1)) throw std::overflow_error("CNNL Sum scratch");
    offset_ = (scratch + alignment - 1) & ~(alignment - 1);
    if (x.numel() > (limit - offset_) / x.element_size()) throw std::overflow_error("CNNL Sum input");
    total_ = offset_ + x.numel() * x.element_size();
  }

#ifdef INFINIOPS_CAMBRICON_SMALL_AXIS_SUM
#ifdef INFINIOPS_CAMBRICON_STRIDED_REDUCE
  int bias_cols_ = 0, bias_pitch_ = 0;
#endif
  bool transpose_ = false;
  ColumnSum columns_{};
  SmallAxis small_{};
#endif
  cnnl::Handle handle_;
  cnnl::Descriptor input_, output_, strided_, packed_;
  std::unique_ptr<std::remove_pointer_t<cnnlReduceDescriptor_t>, ReduceDeleter> reduce_;
  std::size_t copy_bytes_ = 0, reduce_bytes_ = 0, offset_ = 0, total_ = 0;
};

struct cambricon_cnnl_sum final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_sum::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.sum:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<SumKernel>(args, attrs);
      }, device});
#ifdef INFINIOPS_CAMBRICON_STRIDED_REDUCE
  registry.add_variant<Contract>({"cambricon.cnnl.sum.strided", Contract::hash, supports_strided,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<SumKernel>(args, attrs, true);
      }, device});
#endif
#ifdef INFINIOPS_CAMBRICON_ONLINE_TILED_SUM
  // GROUP publishes the same challenger and dispatcher as a CANDIDATE leaf.
  registry.add_challenger<Contract>({"cambricon.cnnl.sum.strided.tiled", Contract::hash, supports_tiled,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<SumKernel>(args, attrs, true);
      }, device}, sdk::online::dispatch<Contract>);
#endif
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_sum)
