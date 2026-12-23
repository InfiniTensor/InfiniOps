#pragma once

#include <infini/ops/contracts/cat.h>
#include <algorithm>
#include <cstdint>
#include <limits>

namespace infini::ops::cuda_style::cat {

// A block never straddles inputs. The launch owns a copy of the live pointers,
// so replay uses captured bindings and eager calls can rebind independently.
struct Batch {
  static constexpr unsigned capacity = 16;
  struct Segment {
    const void *data;
    unsigned width, offset;
  } segments[capacity]{};
};
static_assert(sizeof(Batch) <= 384);

template <class Word>
__global__ void gather(Word *out, Batch batch, unsigned rows, unsigned pitch) {
  const auto segment = batch.segments[blockIdx.y];
  const auto width = segment.width / sizeof(Word);
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rows * width) return;
  const auto row = index / static_cast<unsigned>(width);
  out[row * (pitch / sizeof(Word)) + segment.offset / sizeof(Word) + index % static_cast<unsigned>(width)] =
      static_cast<const Word *>(segment.data)[index];
}

struct Geometry {
  unsigned rows{}, pitch{}, widest{};

  static Geometry describe(const contracts::Cat::Args &a, std::int64_t axis) {
    const auto &out = a.out;
    if (!out.IsContiguous() || !out.numel() || a.inputs.size() < 2 ||
        a.inputs.size() > Batch::capacity || !out.element_size() ||
        out.numel() > std::numeric_limits<unsigned>::max() / out.element_size()) return {};
    if (axis < 0) axis += out.ndim();
    unsigned rows = 1;
    for (std::int64_t i = 0; i < axis; ++i) rows *= out.size(i);
    if (rows < 2) return {};
    const unsigned pitch = out.numel() / rows * out.element_size();
    unsigned widest = 0;
    for (const auto &t : a.inputs) {
      if (!t.IsContiguous() || !t.numel()) return {};
      widest = std::max(widest, static_cast<unsigned>(t.numel() / rows * out.element_size()));
    }
    // Avoid launching a mostly idle grid for severely skewed inputs.
    if (std::uint64_t(widest) * a.inputs.size() > 2ull * pitch) return {};
    return {rows, pitch, widest};
  }

  template <class Stream> void launch(Stream stream, const contracts::Cat::Args &a) const {
    Batch batch;
    auto *out = const_cast<void *>(a.out.data());
    auto alignment = reinterpret_cast<std::uintptr_t>(out);
    unsigned offset = 0, count = 0;
    for (const auto &t : a.inputs) {
      const unsigned bytes = t.numel() / rows * a.out.element_size();
      batch.segments[count++] = {t.data(), bytes, offset};
      alignment |= reinterpret_cast<std::uintptr_t>(t.data()) | bytes;
      offset += bytes;
    }
    const auto submit = [&](auto word) {
      using W = decltype(word);
      constexpr unsigned threads = 256;
      const dim3 grid((widest / sizeof(W) * rows - 1) / threads + 1, count);
      gather<W><<<grid, threads, 0, stream>>>(static_cast<W *>(out), batch, rows, pitch);
    };
    if (!(alignment % 16)) submit(uint4{});
    else if (!(alignment % 4)) submit(std::uint32_t{});
    else if (!(alignment % 2)) submit(std::uint16_t{});
    else submit(std::uint8_t{});
  }
};
} // namespace infini::ops::cuda_style::cat
