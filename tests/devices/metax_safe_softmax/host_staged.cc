// Independent CPU staging check. No device headers or accelerator operations.
// Both halves use the same example merge tree, not an emulation of MACA cub.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#define INFINIOPS_STAGED_DEVICE
#include "../../../providers/metax/maca/safe_softmax/staged.cuh"

namespace {
using namespace infini::ops::metax::safe_rows;
using Row = std::array<float, columns>;

template<unsigned Block, bool Max>
float merge(std::array<float, Block> &p) {
  for (unsigned n = Block / 2; n; n /= 2)
    for (unsigned i = 0; i < n; ++i)
      p[i] = Max ? (p[i] > p[i+n] ? p[i] : p[i+n]) : p[i] + p[i+n];
  return p[0];
}

template<unsigned Block>
void run(unsigned rows) {
  Row input, reference, out, scratch;
  std::array<Stripe<Block>, Block> stripes;
  std::array<float, Block> partial;
  unsigned masked = 0, special = 0;
  for (unsigned r = 0; r < rows; ++r) {
    const auto kind = r % 32;
    for (unsigned c = 0; c < columns; ++c)
      input[c] = (int((r * 401 + c * 79) % 509) - 254) / 13.f;
    if (kind < 6) {
      input.fill(-INFINITY);
      if (kind == 1) input.front() = NAN;
      if (kind == 2) input.back() = -NAN;
      if (kind == 3) input[columns/2] = INFINITY;
      if (kind == 4) input[r % columns] = -FLT_MAX;
      if (kind == 5) input.back() = -0.f;
    } else if (kind == 6) input.back() = INFINITY;
    else if (kind == 7) input.front() = -INFINITY;
    else if (kind == 9) input[r % columns] = FLT_MAX;
    else if (kind == 10) input.fill(-FLT_MAX);
    else if (kind == 11) input.fill(-0.f);
    else if (kind == 12) input.back() = std::numeric_limits<float>::denorm_min();
    else if (kind == 13) input[r % columns] = -95.f;
    if (r == 8 && input[0] != -0x1.ec4ec4p+2f) throw std::runtime_error("old mismatch fixture");

    // Original SoftmaxRows passes, followed by independent row masking.
    partial.fill(-FLT_MAX);
    for (unsigned c = 0; c < columns; ++c) {
      auto &peak = partial[c % Block];
      peak = peak > input[c] ? peak : input[c];
    }
    float peak = merge<Block, true>(partial);
    partial.fill(0.f);
    for (unsigned c = 0; c < columns; ++c) {
      reference[c] = expf(input[c] - peak);
      partial[c % Block] += reference[c];
    }
    const float total = merge<Block, false>(partial);
    const bool clear = std::all_of(input.begin(), input.end(), [](float x){ return x == -INFINITY; });
    for (auto &x : reference) x = clear ? 0.f : x / total;

    bool visible = false;
    for (unsigned t = 0; t < Block; ++t) {
      bool any;
      partial[t] = stripes[t].load(input.data(), t, any);
      visible |= any;
    }
    if (visible == clear) throw std::runtime_error("mask vote");
    peak = merge<Block, true>(partial);
    if (visible)
      for (unsigned t = 0; t < Block; ++t) partial[t] = stripes[t].stage(scratch.data(), t, peak);
    const float divisor = visible ? merge<Block, false>(partial) : 1.f;
    for (unsigned t = 0; t < Block; ++t)
      stripes[t].store(out.data(), scratch.data(), t, divisor, visible);
    if (std::memcmp(reference.data(), out.data(), sizeof(out)))
      throw std::runtime_error("changed CPU bits at row " + std::to_string(r));
    if (clear) ++masked;
    if (std::isnan(reference[0])) ++special;
  }
  std::cout << "host rows=" << rows << " width=" << columns << " block=" << Block
            << " positive_zero_rows=" << masked << " nan_rows=" << special
            << " elements=" << rows*columns << " mismatches=0\n";
}
} // namespace

int main() {
  run<128>(64);
  run<256>(64);
  run<512>(64);
  run<1024>(32768);
  run<1024>(65536);
}
