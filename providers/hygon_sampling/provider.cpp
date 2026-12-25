#include <ATen/ATen.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <infini/ops/hygon_sampling.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "draw.h"

namespace {
#if __has_include(<ATen/hip/MemPool.h>)
using Guard = c10::cuda::CUDAStreamGuard;
using c10::cuda::getStreamFromExternal;
#else
using Guard = c10::hip::HIPStreamGuard;
using c10::hip::getStreamFromExternal;
#endif

at::ScalarType scalar_type(HcuLogitsType dtype) {
  switch (dtype) {
    case HcuLogitsType::F32:
      return at::kFloat;
    case HcuLogitsType::F16:
      return at::kHalf;
    case HcuLogitsType::BF16:
      return at::kBFloat16;
  }
  throw std::invalid_argument("unsupported logits dtype");
}
void download(const at::Tensor& x, void* dst, void* stream, bool async) {
  if (!async) {
    auto host = x.cpu();
    std::memcpy(dst, host.data_ptr(), host.nbytes());
    return;
  }
  auto err =
      hipMemcpyAsync(dst, x.data_ptr(), x.nbytes(), hipMemcpyDeviceToHost,
                     reinterpret_cast<hipStream_t>(stream));
  if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

const char* sample(bool async, int device, void* stream, HcuLogitsType dtype,
                   const void* logits, int64_t positions, int vocab, int batch,
                   const HcuSampleRow* rows, int64_t* ids, int candidates,
                   float* scores, int32_t* candidate_ids) {
  try {
    if (!logits || !rows || !ids || batch <= 0 || vocab <= 0 ||
        candidates < 0 || candidates > vocab ||
        (candidates && (!scores || !candidate_ids)))
      throw std::invalid_argument("invalid sampling buffers");
    Guard guard(
        getStreamFromExternal(reinterpret_cast<hipStream_t>(stream), device));
    const auto gpu = at::Device(at::kCUDA, device);
    std::vector<float> params;
    std::vector<int64_t> indices;
    bool direct = positions == batch;
    bool any_plain = false, all_plain = true;
    int width = std::max(1, candidates);
    for (int i = 0; i < batch; ++i) {
      const auto& r = rows[i];
      if (r.index < 0 || r.index >= positions ||
          !(r.uniform >= 0 && r.uniform < 1) ||
          !(r.top_p >= 0 && r.top_p <= 1) || !std::isfinite(r.temperature) ||
          r.temperature < 0 || (r.top_k < 1 && r.top_k != -1))
        throw std::invalid_argument("invalid sampling row");
      const bool greedy = r.temperature < 1e-6f || r.top_k == 1 || r.top_p == 0;
      int k = greedy ? 1 : (r.top_k == -1 ? vocab : std::min(vocab, r.top_k));
      bool plain = !greedy && k == vocab && r.top_p == 1.f;
      any_plain |= plain;
      all_plain &= plain;
      width = std::max(width, k);
      params.insert(params.end(), {greedy ? 1.f : r.temperature, r.top_p,
                                   static_cast<float>(k), r.uniform});
      direct &= r.index == i;
      indices.push_back(r.index);
    }
    auto x = at::from_blob(
        const_cast<void*>(logits), {positions, vocab},
        at::TensorOptions().device(gpu).dtype(scalar_type(dtype)));
    if (!direct)
      x = x.index_select(
          0, at::from_blob(indices.data(), {batch}, at::kLong).to(gpu));
    // Pinned ATen storage is retired by the allocator after the transfer
    // completes. A blocking upload here would also wait for the model.
    auto staging = at::empty(
        {batch, 4}, at::TensorOptions().dtype(at::kFloat).pinned_memory(true));
    std::memcpy(staging.data_ptr(), params.data(),
                params.size() * sizeof(float));
    auto p = staging.to(gpu, /*non_blocking=*/true);
    auto param = [&](int i) { return p.narrow(1, i, 1); };
    auto fp32 = x.to(at::kFloat);
    auto scaled = (fp32 - std::get<0>(fp32.max(1, true))) / param(0);
    // Always use token-ID order for unrestricted draws, even if a neighbor
    // needs filtering or top scores. Changing the batch must not change RNG.
    at::Tensor plain_ids;
    if (any_plain) {
      auto sums =
          at::empty({batch, 1 + (vocab - 1) / kDrawTile}, scaled.options());
      bool direct_draw = all_plain && !candidates;
      if (!direct_draw)
        plain_ids = at::empty({batch, 1}, scaled.options().dtype(at::kLong));
      auto report = scores && direct_draw
                        ? at::empty({batch, 3}, scaled.options())
                        : at::Tensor();
      draw_unfiltered(stream, scaled.data_ptr<float>(), p.data_ptr<float>(),
                      batch, vocab, sums.data_ptr<float>(),
                      direct_draw ? ids : plain_ids.data_ptr<int64_t>(),
                      report.defined() ? report.data_ptr<float>() : nullptr);
      if (direct_draw) {
        if (scores) download(report, scores, stream, async);
        return nullptr;
      }
    }
    // A stable token-ID tie order keeps draws independent of the largest
    // top-k in a batch. Low-precision logits frequently tie at the cutoff.
    auto [sorted, sorted_ids] = at::sort(scaled, true, -1, true);
    auto values = sorted.narrow(1, 0, width);
    auto order = sorted_ids.narrow(1, 0, width);
    auto rank = at::arange(width, scaled.options());
    auto weights = values.exp();  // Row maxima were already subtracted.
    weights.masked_fill_(rank >= param(2), 0);
    auto cdf = weights.cumsum(1);
    auto mass = cdf.narrow(1, width - 1, 1);
    // Nucleus sampling after top-k renormalization. Keep the crossing token.
    auto count = ((cdf < param(1) * mass).sum(1, true) + 1).clamp_max_(width);
    count = at::where(param(1) == 1, param(2).to(at::kLong), count);
    auto total = cdf.gather(1, count - 1);
    auto index = at::minimum((cdf <= total * param(3)).sum(1, true), count - 1);
    auto chosen = order.gather(1, index);
    if (any_plain)
      chosen =
          at::where((param(2) == vocab) & (param(1) == 1), plain_ids, chosen);
    at::from_blob(ids, {batch, 1}, scaled.options().dtype(at::kLong))
        .copy_(chosen);
    if (scores) {
      auto sums =
          at::empty({batch, 1 + (vocab - 1) / kDrawTile}, scaled.options());
      auto report = at::empty({batch, 3 + candidates}, scaled.options());
      auto top =
          at::empty({batch, candidates}, scaled.options().dtype(at::kInt));
      score_filtered(stream, scaled.data_ptr<float>(), sorted.data_ptr<float>(),
                     sorted_ids.data_ptr<int64_t>(), ids,
                     total.data_ptr<float>(), count.data_ptr<int64_t>(), batch,
                     vocab, candidates, sums.data_ptr<float>(),
                     report.data_ptr<float>(), top.data_ptr<int32_t>());
      download(report, scores, stream, async);
      if (candidates) download(top, candidate_ids, stream, async);
    }
    return nullptr;
  } catch (const std::exception& e) {
    thread_local std::string error;
    error = e.what();
    return error.c_str();
  }
}
}  // namespace

extern "C" const char* infiniops_hcu_sample_v1(
    int device, void* stream, HcuLogitsType dtype, const void* logits,
    int64_t positions, int vocab, int batch, const HcuSampleRow* rows,
    int64_t* ids, int candidates, float* scores, int32_t* candidate_ids) {
  return sample(false, device, stream, dtype, logits, positions, vocab, batch,
                rows, ids, candidates, scores, candidate_ids);
}

extern "C" const char* infiniops_hcu_sample_async_v1(
    int device, void* stream, HcuLogitsType dtype, const void* logits,
    int64_t positions, int vocab, int batch, const HcuSampleRow* rows,
    int64_t* ids, int candidates, float* scores, int32_t* candidate_ids) {
  return sample(true, device, stream, dtype, logits, positions, vocab, batch,
                rows, ids, candidates, scores, candidate_ids);
}
