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
}  // namespace

extern "C" const char* infiniops_hcu_sample_v1(
    int device, void* stream, HcuLogitsType dtype, const void* logits,
    int64_t positions, int vocab, int batch, const HcuSampleRow* rows,
    int64_t* ids, int candidates, float* scores, int32_t* candidate_ids) {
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
    auto p = at::from_blob(params.data(), {batch, 4}, at::kFloat).to(gpu);
    auto param = [&](int i) { return p.narrow(1, i, 1); };
    auto fp32 = x.to(at::kFloat);
    auto scaled = (fp32 - std::get<0>(fp32.max(1, true))) / param(0);
    // A stable token-ID tie order keeps draws independent of the largest
    // top-k in a batch. Low-precision logits frequently tie at the cutoff.
    auto [sorted, sorted_ids] = at::sort(scaled, true, -1, true);
    auto values = sorted.narrow(1, 0, width);
    auto order = sorted_ids.narrow(1, 0, width);
    auto rank = at::arange(width, scaled.options());
    auto weights = (values - values.narrow(1, 0, 1)).exp_();
    weights.masked_fill_(rank >= param(2), 0);
    auto cdf = weights.cumsum(1);
    auto mass = cdf.narrow(1, width - 1, 1);
    // Nucleus sampling after top-k renormalization. Keep the crossing token.
    auto count = ((cdf < param(1) * mass).sum(1, true) + 1).clamp_max_(width);
    count = at::where(param(1) == 1, param(2).to(at::kLong), count);
    auto total = cdf.gather(1, count - 1);
    auto index = at::minimum((cdf <= total * param(3)).sum(1, true), count - 1);
    auto chosen = order.gather(1, index);
    at::from_blob(ids, {batch, 1}, scaled.options().dtype(at::kLong))
        .copy_(chosen);
    if (scores) {
      auto log_z = at::logsumexp(scaled, {1}, true);
      auto selected = scaled.gather(1, chosen);
      auto lp = selected - log_z;
      auto behavior = selected - values.narrow(1, 0, 1) - total.log();
      auto report = at::cat({lp, behavior, count.to(at::kFloat),
                             values.narrow(1, 0, candidates) - log_z},
                            1)
                        .cpu();
      std::memcpy(scores, report.data_ptr(), report.nbytes());
      if (candidates) {
        auto top = order.narrow(1, 0, candidates).to(at::kInt).contiguous();
        auto host = top.cpu();
        std::memcpy(candidate_ids, host.data_ptr(), host.nbytes());
      }
    }
    return nullptr;
  } catch (const std::exception& e) {
    thread_local std::string error;
    error = e.what();
    return error.c_str();
  }
}
