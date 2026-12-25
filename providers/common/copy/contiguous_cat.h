#pragma once

#include "transfer.h"
#include <infini/ops/contracts/cat.h>

#include <cstdint>
#include <vector>

namespace infini::ops::movement::contiguous_cat {
using Contract = contracts::Cat;
namespace rt = infini::rt::runtime;

inline bool dense(const Contract::Args &args) {
  if (!args.out.IsContiguous()) return false;
  for (const auto &t : args.inputs)
    if (!t.IsContiguous()) return false;
  return true;
}

inline Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
  // Cat retains no graph handles. DTK exposes a HIP stream but may not
  // expose a CUDA driver context. The DTK provider checks HIP ownership.
  if (ctx.device.type() == Device::Type::kHygon) {
    int current = -1;
    if (!ctx.stream || infini::rt::runtime_device_type() != ctx.device.type() ||
        rt::GetDevice(&current) != rt::kSuccess || current != ctx.device.index())
      return Support::No("Cat requires an active DTK execution stream");
  } else {
    auto device = transfer::supports(ctx);
    if (!device) return device;
  }
  if (dense(args)) return Support::Yes();
  // Limit actual submissions, not tensor elements. A large padded view
  // can require just two transfers, a small transpose thousands.
  std::size_t remaining = 4096;
  for (const auto &x : args.inputs) {
    const auto count = transfer::Runs::describe(x, x, args.out).count;
    if (count > remaining) return Support::No("strided Cat exceeds the device copy submission budget");
    remaining -= count;
  }
  return Support::Yes();
}

inline void copy_rows(rt::Stream stream, char *destination, const char *source,
                      std::size_t outer, std::size_t bytes, std::size_t output_pitch) {
  for (std::size_t row = 0; row < outer; ++row)
    transfer::submit(stream, destination + row * output_pitch, source + row * bytes, bytes);
}

// Cat V1 validates axis, shape, aliasing and spans. Slices are expressed
// relative to the live output view, including a possible storage offset.
class Layout {
  struct Slice {
    transfer::Runs runs;
    std::size_t offset;
  };
  std::vector<Slice> slices_;
  std::size_t rows_ = 0;
  std::size_t pitch_ = 0;

public:
  Layout(const Contract::Args &args, const Contract::Attrs &attrs) {
    if (!args.out.numel()) return;
    const auto rank = static_cast<std::int64_t>(args.out.ndim());
    const auto axis = std::size_t(attrs.dim < 0 ? attrs.dim + rank : attrs.dim);
    if (dense(args)) {
      rows_ = 1;
      for (std::size_t i = 0; i < axis; ++i) rows_ *= args.out.size(i);
      pitch_ = (args.out.numel() / rows_) * args.out.element_size();
      return;
    }
    slices_.reserve(args.inputs.size());
    std::size_t start = 0;
    for (const auto &x : args.inputs) {
      slices_.push_back({transfer::Runs::describe(x, x, args.out), start * args.out.stride(axis)});
      start += x.size(axis);
    }
  }

  template<class Submit>
  void execute(rt::Stream stream, const Contract::Args &args, Submit submit) const {
    if (!slices_.empty()) {
      for (std::size_t i = 0; i < slices_.size(); ++i) {
        const auto &x = args.inputs[i];
        slices_[i].runs.each(x, x, args.out, slices_[i].offset,
          [&](char *dst, const char *src, std::size_t bytes) {
            submit(stream, dst, src, 1, bytes, bytes);
          });
      }
      return;
    }
    if (!rows_) return;
    auto *output = static_cast<char *>(const_cast<void *>(args.out.data()));
    std::size_t offset = 0;
    for (const auto &input : args.inputs) {
      if (!input.numel()) continue;
      const auto bytes = (input.numel() / rows_) * args.out.element_size();
      submit(stream, output + offset, static_cast<const char *>(input.data()), rows_, bytes, pitch_);
      offset += bytes;
    }
  }
};
} // namespace infini::ops::movement::contiguous_cat
