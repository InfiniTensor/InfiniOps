#include <infini/ops/contracts/cat.h>
#include <infini/rt.h>
#include "../../../common/copy/contiguous_cat.h"
#include <cnrt.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void cam_cat_copy_rows(cnrtQueue_t, const char*, char*,
                                  std::size_t, std::size_t, std::size_t, std::size_t);

extern "C" void cam_cat_copy_view(cnrtQueue_t, const char*, char*, std::size_t, std::size_t,
                                  std::size_t, std::size_t, std::size_t, std::size_t,
                                  std::size_t, std::size_t);

#ifdef INFINIOPS_CAMBRICON_CAT_ROWS8
#include "rows.h"
extern "C" void cam_cat_rows8(cnrtQueue_t, char*, const cambricon_cat::RowBatch&);
#endif

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace rt = infini::rt::runtime;
constexpr auto device = Device::Type::kCambricon;

// Cat's contract validates rank, axis, strides and the addressable byte span.
// Flatten the prefix only if each successive row starts one fixed pitch later.
// Return zero for an unsupported nonempty view. data() already includes its offset.
std::size_t input_pitch(const Tensor& input, int64_t dim) {
  if (!input.numel()) return 0;
  const auto rank = static_cast<int64_t>(input.ndim());
  const auto axis = dim < 0 ? dim + rank : dim;
  std::size_t expected = 1, pitch = 0;
  for (auto i = rank; i-- > 0;) {
    const auto extent = input.size(i);
    if (extent == 1) continue;
    const auto stride = static_cast<std::size_t>(input.stride(i));
    if (i < axis && !pitch) {
      if (stride < expected) return 0;
      pitch = stride;
    } else if (stride != expected) {
      return 0;
    }
    if (stride > std::numeric_limits<std::size_t>::max() / extent) return 0;
    expected = stride * extent;
  }
  return (pitch ? pitch : expected) * input.element_size();
}

#ifdef INFINIOPS_CAMBRICON_CAT_ROWS8
bool rows8(const Contract::Args& args, const Contract::Attrs& attrs) {
  return args.out.ndim() == 2 && args.out.size(0) == 8 &&
         (attrs.dim == 1 || attrs.dim == -1) &&
         (args.out.dtype() == DataType::kFloat32 || args.out.dtype() == DataType::kBFloat16);
}
#endif

bool pitched(const Contract::Args &args, const Contract::Attrs &attrs) {
  if (!args.out.IsContiguous()) return false;
#ifdef INFINIOPS_CAMBRICON_CAT_ROWS8
  // This predicate also runs on every strict rebind. The rank-two case
  // needs only the row layout, not a full prefix/suffix product.
  if (rows8(args, attrs)) {
    for (const auto& x : args.inputs) {
      const auto width = x.size(1);
      if (!width) continue;
      const auto stride = std::size_t(x.stride(0));
      if ((width > 1 && x.stride(1) != 1) || stride < width ||
          stride > std::numeric_limits<std::size_t>::max() / 8) return false;
    }
    return true;
  }
#endif
  for (const auto &x : args.inputs)
    if (x.numel() && !input_pitch(x, attrs.dim)) return false;
  return true;
}

#ifdef INFINIOPS_CAMBRICON_CAT_HEADS
extern "C" void cam_cat_heads(cnrtQueue_t, const char*, const char*, char*, int, int);

// A dense left half and the first half of a transposed [1,T,H,256]
// projection. The contract already checked the common extents and spans.
// Only these views bypass the generic 4096-transfer budget: they need one
// launch regardless of T. A singleton batch has no pitch requirement.
bool head_pair(const Contract::Args& args, const Contract::Attrs& attrs) {
  const auto& y = args.out;
  if (y.ndim() != 4 || args.inputs.size() != 2 || (attrs.dim != 3 && attrs.dim != -1) ||
      y.dtype() != DataType::kBFloat16 || y.size(0) != 1 || y.size(3) != 256 ||
      (y.size(1) != 4 && y.size(1) != 8) || y.size(2) < 256 || y.size(2) > 1024 ||
      !y.IsContiguous()) return false;
  const auto& a = args.inputs[0];
  const auto& b = args.inputs[1];
  return a.size(3) == 128 && a.IsContiguous() && b.stride(3) == 1 &&
         b.stride(1) == 256 && b.stride(2) == int(y.size(1)) * 256;
}
#endif

Support supports(const Context& context, const Contract::Args& args, const Contract::Attrs& attrs) {
  if (context.device.type() != device)
    return Support::No("Cambricon Cat requires a Cambricon device");
#ifdef INFINIOPS_CAMBRICON_CAT_HEADS
  if (head_pair(args, attrs)) return movement::transfer::supports(context);
#endif
  if (pitched(args, attrs)) return movement::transfer::supports(context);
  return movement::contiguous_cat::supports(context, args, attrs);
}

// A transpose can make the pitch change at a head boundary. Keep the
// generic qualification rules, but submit one launch per input rather
// than one host transfer per row of an already supported layout.
bool view_rows(const Contract::Args& args, const Contract::Attrs& attrs) {
  if (args.out.ndim() != 4 || !args.out.IsContiguous() || !args.out.numel() ||
      (attrs.dim != -1 && attrs.dim != 3))
    return false;
  for (const auto& x : args.inputs) {
    if (!x.numel()) continue;
    if (x.ndim() != 4 || x.stride(3) != 1 || x.stride(0) < 0 ||
        x.stride(1) < 0 || x.stride(2) < 0)
      return false;
  }
  return true;
}

class Plan final : public sdk::Implementation<Contract> {
#ifdef INFINIOPS_CAMBRICON_CAT_HEADS
  bool head_pair_ = false;
#endif
  bool view_rows_ = false;
  std::vector<std::size_t> pitches_;
  std::optional<movement::contiguous_cat::Layout> strided_;

#ifdef INFINIOPS_CAMBRICON_CAT_ROWS8
  std::vector<cambricon_cat::RowBatch> batches_;
  std::vector<std::size_t> indices_;

  bool prepare_rows8(const Contract::Args& args, const Contract::Attrs& attrs) {
    using cambricon_cat::RowBatch;
    const auto& out = args.out;
    if (!rows8(args, attrs) || !out.IsContiguous()) return false;

    // The public rule checks nonnegative strides and address ranges. Rows
    // need not be disjoint on read, including broadcast (zero row pitch).
    const auto unit = out.element_size();
    const auto limit = std::numeric_limits<std::uint32_t>::max() / unit;
    std::size_t active = 0;
    for (const auto& x : args.inputs) {
      const auto width = x.size(1);
      if (!width) continue;
      if ((width > 1 && x.stride(1) != 1) || width > limit ||
          std::size_t(x.stride(0)) > limit)
        return false;
      ++active;
    }
    if (active < 2) return false;

    indices_.reserve(active);
    batches_.resize((active - 1) / RowBatch::capacity + 1);
    for (auto& batch : batches_) batch.output_pitch = out.size(1) * unit;
    for (std::size_t i = 0; i < args.inputs.size(); ++i) {
      const auto& x = args.inputs[i];
      if (!x.size(1)) continue;
      auto& batch = batches_[indices_.size() / RowBatch::capacity];
      batch.slices[batch.count++] = {nullptr, std::uint32_t(x.size(1) * unit),
                                     std::uint32_t(x.stride(0) * unit)};
      indices_.push_back(i);
    }
    return true;
  }

  void copy_rows8(cnrtQueue_t queue, const Contract::Args& args, char* output) const {
    std::size_t i = 0;
    // Copy immutable geometry locally. Only addresses depend on this run.
    for (auto batch : batches_) {
      auto* destination = output;
      for (int j = 0; j < batch.count; ++j) {
        auto& slice = batch.slices[j];
        slice.input = static_cast<const char*>(args.inputs[indices_[i++]].data());
        output += slice.bytes;
      }
      cam_cat_rows8(queue, destination, batch);
      if (cnrtGetLastError() != cnrtSuccess)
        throw std::runtime_error("Cambricon Cat row batch launch failed");
    }
  }
#endif

 public:
  Plan(const Contract::Args& args, const Contract::Attrs& attrs) {
#ifdef INFINIOPS_CAMBRICON_CAT_ROWS8
    if (prepare_rows8(args, attrs)) return;
#endif
#ifdef INFINIOPS_CAMBRICON_CAT_HEADS
    head_pair_ = head_pair(args, attrs);
    if (head_pair_) return;
#endif
    if (!pitched(args, attrs)) {
      view_rows_ = view_rows(args, attrs);
      if (!view_rows_) strided_.emplace(args, attrs);
      return;
    }
    pitches_.reserve(args.inputs.size());
    for (const auto& input : args.inputs) pitches_.push_back(input_pitch(input, attrs.dim));
  }

  void execute(const Context& context, const Contract::Args& args, const Contract::Attrs& attrs) override {
    if (strided_)
      return strided_->execute(static_cast<rt::Stream>(context.stream), args,
                               movement::contiguous_cat::copy_rows);
    if (!args.out.numel()) return;
    auto* output = static_cast<char*>(const_cast<void*>(args.out.data()));
#ifdef INFINIOPS_CAMBRICON_CAT_ROWS8
    if (!batches_.empty())
      return copy_rows8(static_cast<cnrtQueue_t>(context.stream), args, output);
#endif
#ifdef INFINIOPS_CAMBRICON_CAT_HEADS
    if (head_pair_) {
      cam_cat_heads(static_cast<cnrtQueue_t>(context.stream),
                    static_cast<const char*>(args.inputs[0].data()),
                    static_cast<const char*>(args.inputs[1].data()), output,
                    int(args.out.size(1)), int(args.out.size(2)));
      if (cnrtGetLastError() != cnrtSuccess)
        throw std::runtime_error("Cambricon Cat head pair launch failed");
      return;
    }
#endif
    const auto rank = static_cast<int64_t>(args.out.ndim());
    const auto axis = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
    std::size_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= args.out.size(i);
    const auto element_size = args.out.element_size();
    const auto output_pitch = (args.out.numel() / outer) * element_size;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < args.inputs.size(); ++i) {
      const auto& input = args.inputs[i];
      if (!input.numel()) continue;
      const auto bytes = (input.numel() / outer) * element_size;
      const auto* source = static_cast<const char*>(input.data());
      if (view_rows_) {
        cam_cat_copy_view(static_cast<cnrtQueue_t>(context.stream), source, output + offset,
                          bytes, output_pitch, outer, input.size(1), input.size(2),
                          input.stride(0) * element_size, input.stride(1) * element_size,
                          input.stride(2) * element_size);
        if (cnrtGetLastError() != cnrtSuccess)
          throw std::runtime_error("Cambricon Cat view copy launch failed");
      } else if (outer == 1) {
        movement::transfer::submit(static_cast<rt::Stream>(context.stream), output + offset, source, bytes);
      } else {
        cam_cat_copy_rows(static_cast<cnrtQueue_t>(context.stream), source, output + offset,
                          bytes, pitches_[i], output_pitch, outer);
        if (cnrtGetLastError() != cnrtSuccess)
          throw std::runtime_error("Cambricon Cat pitched copy launch failed");
      }
      offset += bytes;
    }
  }
};

struct cambricon_bang_cat final {
  static void publish(sdk::Registry& registry);
};

void cambricon_bang_cat::publish(sdk::Registry& registry) {
  const auto id = std::string("cambricon.bang.cat:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context&, const Contract::Args& args, const Contract::Attrs& attrs) {
        return std::make_unique<Plan>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
}  // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_cat)
