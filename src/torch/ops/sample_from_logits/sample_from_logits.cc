#if defined(WITH_HYGON) || defined(WITH_NVIDIA)
#include "torch/ops/sample_from_logits/sample_from_logits.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "native/cuda/ops/sample_from_logits/draw.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void AtenSampleFromLogits<kDev>::operator()(
    const Tensor logits, const Tensor top_k, const Tensor top_p,
    const Tensor temperatures, const Tensor uniforms,
    const std::optional<Tensor> indices, Tensor out,
    std::optional<Tensor> scores, std::optional<Tensor> candidate_ids) const {
  TORCH_CHECK(supports(logits, top_k, top_p, temperatures, uniforms, indices,
                       out, scores, candidate_ids),
              "Invalid sampling tensor metadata.");
  const auto device = logits.device().index();
  const TorchStreamGuard<kDev> guard{stream_, device};
  const auto gpu = at::Device(at::kCUDA, device);
  const auto positions = static_cast<int64_t>(logits.size(0));
  TORCH_CHECK(logits.size(1) <= std::numeric_limits<int>::max() - 3 &&
                  out.size(0) <= std::numeric_limits<int>::max() / 4,
              "Sampling dimensions exceed kernel limits.");
  const int vocab = logits.size(1);
  const int batch = out.size(0);
  const int candidates = candidate_ids ? candidate_ids->size(1) : 0;
  auto* ids = static_cast<int64_t*>(out.data());
  auto* scores_ptr = scores ? static_cast<float*>(scores->data()) : nullptr;
  std::vector<float> params;
  params.reserve(size_t(batch) * 4);
  bool any_plain = false, all_plain = true;
  int width = std::max(1, candidates);
  // Parameter contents can change on every invocation, including cache hits.
  for (int i = 0; i < batch; ++i) {
    const float temperature = static_cast<const float*>(temperatures.data())[i];
    const float u = static_cast<const float*>(uniforms.data())[i];
    const float p = static_cast<const float*>(top_p.data())[i];
    const int limit = static_cast<const int32_t*>(top_k.data())[i];
    TORCH_CHECK(u >= 0 && u < 1 && p >= 0 && p <= 1 &&
                    std::isfinite(temperature) && temperature >= 0 &&
                    (limit == -1 || limit > 0),
                "Invalid sampling parameters for row ", i, ".");
    const bool greedy = temperature < 1e-6f || limit == 1 || p == 0;
    const int k = greedy ? 1 : (limit == -1 ? vocab : std::min(vocab, limit));
    const bool plain = !greedy && k == vocab && p == 1.f;
    any_plain |= plain;
    all_plain &= plain;
    width = std::max(width, k);
    params.insert(params.end(),
                  {greedy ? 1.f : temperature, p, static_cast<float>(k), u});
  }
  auto x = at::from_blob(
      const_cast<void*>(logits.data()), {positions, vocab},
      at::TensorOptions().device(gpu).dtype(ToAtenDataType(logits.dtype())));
  if (indices) {
    auto ix = at::empty(
        {batch}, at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    auto* rows = static_cast<const int64_t*>(indices->data());
    for (int i = 0; i < batch; ++i) {
      TORCH_CHECK(rows[i] >= 0 && rows[i] < positions,
                  "Sampling index out of bounds at row ", i, ".");
      ix.data_ptr<int64_t>()[i] = rows[i];
    }
    x = x.index_select(0, ix.to(gpu, /*non_blocking=*/true));
  }
  // Pinned ATen storage is retired by the allocator after the transfer
  // completes. A blocking upload here would also wait for the model.
  auto staging = at::empty(
      {batch, 4}, at::TensorOptions().dtype(at::kFloat).pinned_memory(true));
  std::memcpy(staging.data_ptr(), params.data(), params.size() * sizeof(float));
  at::Tensor p = staging.to(gpu, /*non_blocking=*/true);
  auto param = [&](int i) { return p.narrow(1, i, 1); };
  auto fp32 = x.to(at::kFloat);
  at::Tensor scaled = (fp32 - std::get<0>(fp32.max(1, true))) / param(0);
  // Always use token-ID order for unrestricted draws, even if a neighbor
  // needs filtering or top scores. Changing the batch must not change RNG.
  at::Tensor plain_ids;
  if (any_plain) {
    auto sums = at::empty({batch, 1 + (vocab - 1) / cuda_sampling::kDrawTile},
                          scaled.options());
    bool direct_draw = all_plain && !candidates;
    if (!direct_draw)
      plain_ids = at::empty({batch, 1}, scaled.options().dtype(at::kLong));

    const char* error = cuda_sampling::draw_unfiltered(
        stream_, scaled.data_ptr<float>(), p.data_ptr<float>(), batch, vocab,
        sums.data_ptr<float>(),
        direct_draw ? ids : plain_ids.data_ptr<int64_t>(),
        direct_draw ? scores_ptr : nullptr);
    TORCH_CHECK(!error, "Unfiltered draw failed: ", error);
    if (direct_draw) return;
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
  at::Tensor count =
      ((cdf < param(1) * mass).sum(1, true) + 1).clamp_max_(width);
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
    auto sums = at::empty({batch, 1 + (vocab - 1) / cuda_sampling::kDrawTile},
                          scaled.options());

    const char* error = cuda_sampling::score_filtered(
        stream_, scaled.data_ptr<float>(), sorted.data_ptr<float>(),
        sorted_ids.data_ptr<int64_t>(), ids, total.data_ptr<float>(),
        count.data_ptr<int64_t>(), batch, vocab, candidates,
        sums.data_ptr<float>(), scores_ptr,
        candidate_ids ? static_cast<int32_t*>(candidate_ids->data()) : nullptr);
    TORCH_CHECK(!error, "Sampling score calculation failed: ", error);
  }
}

#ifdef WITH_HYGON
template class AtenSampleFromLogits<Device::Type::kHygon>;
#endif
#ifdef WITH_NVIDIA
template class AtenSampleFromLogits<Device::Type::kNvidia>;
#endif
}  // namespace infini::ops
#endif
