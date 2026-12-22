#include <ATen/ops/from_blob.h>
#include <c10/core/StreamGuard.h>

#include <cstdio>

#include "framework/core/MLUStream.h"
#include "torch_mlu_ops.h"

namespace {
at::Tensor view(const void* data, at::IntArrayRef shape, at::ScalarType type,
                c10::DeviceIndex device) {
  return at::from_blob(const_cast<void*>(data), shape,
                       at::TensorOptions()
                           .device(at::Device(at::kPrivateUse1, device))
                           .dtype(type));
}
}  // namespace

extern "C" int infiniops_cambricon_masked_indexer_select_paged_kv(
    void* queue, const void** tensors, const int64_t* sizes, int device,
    double scale, int64_t ratio) {
  try {
    c10::StreamGuard guard(torch_mlu::getStreamFromExternal(
                               static_cast<cnrtQueue_t>(queue), device)
                               .unwrap());
    const auto [batch, pages, page_size, width, topk, float_scores] =
        *reinterpret_cast<const int64_t (*)[6]>(sizes);
    const auto bf16 = at::kBFloat16;
    const auto i32 = at::kInt;
    auto q = view(tensors[0], {batch, 1, 64, 128}, bf16, device);
    auto cache = view(tensors[1], {pages, 1, page_size, 128}, bf16, device);
    auto weights = view(tensors[2], {batch, 1, 64, 1}, bf16, device);
    auto actual = view(tensors[3], {batch, width}, i32, device);
    auto logical = view(tensors[4], {batch, width}, i32, device);
    auto lengths = view(tensors[5], {batch}, i32, device);
    auto indices = view(tensors[6], {batch, 1, topk}, i32, device);
    auto selected = view(tensors[7], {batch}, i32, device);
    tmo::torch_api::masked_indexer_select_paged_kv(
        q, cache, weights, logical, std::nullopt, std::nullopt, lengths, actual,
        false, topk, page_size, scale, std::nullopt, std::nullopt, indices,
        selected, bool(float_scores), ratio);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

extern "C" int infiniops_cambricon_fused_mhc(void* queue, void** tensors,
                                             int64_t batch, int device,
                                             int64_t sinkhorn_iter,
                                             double eps) {
  try {
    c10::StreamGuard guard(torch_mlu::getStreamFromExternal(
                               static_cast<cnrtQueue_t>(queue), device)
                               .unwrap());
    constexpr int64_t hidden = 4096;
    const auto bf16 = at::kBFloat16;
    const auto f32 = at::kFloat;
    const auto x = view(tensors[0], {batch, hidden}, bf16, device);
    const auto residual = view(tensors[1], {batch, 4, hidden}, bf16, device);
    const auto fn = view(tensors[2], {24, 4 * hidden}, bf16, device);
    const auto gamma = view(tensors[3], {hidden}, bf16, device);
    const auto post = view(tensors[4], {batch, 4}, f32, device);
    const auto comb = view(tensors[5], {batch, 4, 4}, f32, device);
    const auto scale = view(tensors[6], {3}, f32, device);
    const auto base = view(tensors[7], {24}, f32, device);
    const auto norm_out = view(tensors[8], {batch, hidden}, bf16, device);
    const auto residual_out =
        view(tensors[9], {batch, 4, hidden}, bf16, device);
    const auto post_out = view(tensors[10], {batch, 4}, f32, device);
    const auto comb_out = view(tensors[11], {batch, 4, 4}, f32, device);
    tmo::torch_api::fused_mhc(x, residual, fn, gamma, post, comb, scale, base,
                              norm_out, residual_out, post_out, comb_out,
                              sinkhorn_iter, eps);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
