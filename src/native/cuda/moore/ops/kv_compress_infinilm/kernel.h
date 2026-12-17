// Pooling adapted from InfiniCore f16d6bb0fcc244cc4b393004551c318f62331d79,
// ops/deepseek_v4_compress_stateful/deepseek_v4_compress_stateful_kernel.cu.
// MIT: LICENSES/InfiniCore-MIT.txt. Use bounded reference states and FP32
// projections instead of the upstream paged state/variable-dtype interface.
#ifndef INFINI_OPS_MOORE_KV_COMPRESS_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_KV_COMPRESS_INFINILM_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "base/kv_compress_infinilm.h"
#include "kernel.cuh"
#include "native/cuda/moore/caster.cuh"

namespace infini::ops {

template <>
class Operator<KvCompressInfinilm, Device::Type::kMoore>
    : public KvCompressInfinilm {
 public:
  bool capture_safe() const override { return true; }

  Operator(const Tensor kv, const Tensor scores, const Tensor ape,
           const Tensor starts, const Tensor slots, int64_t cache_capacity,
           Tensor kv_state, Tensor score_state, Tensor out, Tensor positions,
           Tensor cache_slots, Tensor counts)
      : KvCompressInfinilm(kv, scores, ape, starts, slots, cache_capacity,
                           kv_state, score_state, out, positions, cache_slots,
                           counts) {}

  void operator()(const Tensor kv, const Tensor scores, const Tensor ape,
                  const Tensor starts, const Tensor slots,
                  int64_t cache_capacity, Tensor kv_state, Tensor score_state,
                  Tensor out, Tensor positions, Tensor cache_slots,
                  Tensor counts) const override {
    if (!out.numel()) return;
    DispatchFunc<List<DataType::kBFloat16, DataType::kFloat32>>(
        out.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          const auto run = [&](auto ratio_tag) {
            constexpr int ratio = decltype(ratio_tag)::value;
            const bool short_group = ratio == 4 && kv.size(1) <= 8;
            const int columns = short_group ? 32 : 256;
            const auto kernel =
                short_group ? moore_kv_compress_detail::CompressShort<T>
                            : moore_kv_compress_detail::CompressSlots<ratio, T>;
            kernel<<<dim3((out.size(2) + columns - 1) / columns, kv.size(0)),
                     short_group ? 512 : 256, 0,
                     static_cast<musaStream_t>(stream_)>>>(
                static_cast<const float*>(kv.data()),
                static_cast<const float*>(scores.data()),
                static_cast<const float*>(ape.data()),
                static_cast<const int32_t*>(starts.data()),
                static_cast<const int32_t*>(slots.data()), cache_capacity,
                kv.size(1), out.size(2), kv.stride(0), kv.stride(1),
                scores.stride(0), scores.stride(1), kv_state.stride(0),
                score_state.stride(0), static_cast<float*>(kv_state.data()),
                static_cast<float*>(score_state.data()),
                static_cast<T*>(out.data()),
                static_cast<int64_t*>(positions.data()),
                static_cast<int64_t*>(cache_slots.data()),
                static_cast<int32_t*>(counts.data()));
          };
          if (ape.size(0) == 4)
            run(std::integral_constant<int, 4>{});
          else
            run(std::integral_constant<int, 128>{});
        },
        "Moore KvCompressInfinilm");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }

  Operator(const std::vector<Tensor> kv_rows,
           const std::vector<Tensor> score_rows, const Tensor ape,
           const std::vector<int64_t> starts, std::vector<Tensor> kv_states,
           std::vector<Tensor> score_states, std::vector<Tensor> outputs,
           std::vector<Tensor> position_rows)
      : KvCompressInfinilm(kv_rows, score_rows, ape, starts, kv_states,
                           score_states, outputs, position_rows) {}

  static bool supports(const Tensor kv, const Tensor scores, const Tensor ape,
                       std::optional<Tensor>, const int64_t,
                       const Tensor kv_state, const Tensor score_state,
                       const Tensor out, std::optional<Tensor>) {
    for (const auto tensor : {kv, scores})
      if (tensor.ndim() != 2 || tensor.dtype() != DataType::kFloat32 ||
          tensor.stride(1) != 1 || tensor.stride(0) < tensor.size(1) ||
          tensor.device() != kv.device())
        return false;
    for (const auto tensor : {ape, kv_state, score_state})
      if (tensor.dtype() != DataType::kFloat32 || !tensor.IsContiguous() ||
          tensor.device() != kv.device())
        return false;
    return (out.dtype() == DataType::kBFloat16 ||
            out.dtype() == DataType::kFloat32) &&
           out.IsContiguous() && out.device() == kv.device() &&
           out.ndim() == 2 && (out.size(1) == 128 || out.size(1) == 512);
  }

  Operator(const Tensor kv, const Tensor scores, const Tensor ape,
           std::optional<Tensor> valid_tokens, const int64_t start_pos,
           Tensor kv_state, Tensor score_state, Tensor out,
           std::optional<Tensor> output_positions = std::nullopt)
      : KvCompressInfinilm(kv, scores, ape, valid_tokens, start_pos, kv_state,
                           score_state, out, output_positions) {
    assert(supports(kv, scores, ape, valid_tokens, start_pos, kv_state,
                    score_state, out, output_positions));
  }

  void operator()(
      const Tensor kv, const Tensor scores, const Tensor ape,
      std::optional<Tensor> valid_tokens, const int64_t start_pos,
      Tensor kv_state, Tensor score_state, Tensor out,
      std::optional<Tensor> output_positions = std::nullopt) const override {
    const auto dim = out.size(1);
    DispatchFunc<List<DataType::kBFloat16, DataType::kFloat32>>(
        out.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          if (kv.size(0) > 128 && !valid_tokens) {
            const auto run = [&](auto ratio_tag) {
              constexpr int ratio = decltype(ratio_tag)::value;
              const auto stream = static_cast<musaStream_t>(stream_);
              moore_kv_compress_detail::Prefill<ratio, T>
                  <<<dim3(out.size(0), (dim + 255) / 256), 256, 0, stream>>>(
                      static_cast<const float*>(kv.data()),
                      static_cast<const float*>(scores.data()),
                      static_cast<const float*>(ape.data()), start_pos, dim,
                      kv.stride(0), scores.stride(0),
                      static_cast<const float*>(kv_state.data()),
                      static_cast<const float*>(score_state.data()),
                      static_cast<T*>(out.data()),
                      output_positions
                          ? static_cast<int64_t*>(output_positions->data())
                          : nullptr);
              const auto width = dim * (ratio == 4 ? 2 : 1);
              moore_kv_compress_detail::FinishPrefill<ratio>
                  <<<(width * ratio * (ratio == 4 ? 2 : 1) + 255) / 256, 256, 0,
                     stream>>>(static_cast<const float*>(kv.data()),
                               static_cast<const float*>(scores.data()),
                               static_cast<const float*>(ape.data()), start_pos,
                               kv.size(0), dim, kv.stride(0), scores.stride(0),
                               static_cast<float*>(kv_state.data()),
                               static_cast<float*>(score_state.data()));
            };
            if (ape.size(0) == 4)
              run(std::integral_constant<int, 4>{});
            else
              run(std::integral_constant<int, 128>{});
          } else if (ape.size(0) == 4)
            moore_kv_compress_detail::Compress<4, T>
                <<<(dim + 255) / 256, 256, 0,
                   static_cast<musaStream_t>(stream_)>>>(
                    static_cast<const float*>(kv.data()),
                    static_cast<const float*>(scores.data()),
                    static_cast<const float*>(ape.data()), start_pos,
                    kv.size(0), dim, kv.stride(0), scores.stride(0),
                    static_cast<float*>(kv_state.data()),
                    static_cast<float*>(score_state.data()),
                    static_cast<T*>(out.data()),
                    valid_tokens
                        ? static_cast<const int64_t*>(valid_tokens->data())
                        : nullptr,
                    output_positions
                        ? static_cast<int64_t*>(output_positions->data())
                        : nullptr);
          else
            moore_kv_compress_detail::Compress<128, T>
                <<<(dim + 255) / 256, 256, 0,
                   static_cast<musaStream_t>(stream_)>>>(
                    static_cast<const float*>(kv.data()),
                    static_cast<const float*>(scores.data()),
                    static_cast<const float*>(ape.data()), start_pos,
                    kv.size(0), dim, kv.stride(0), scores.stride(0),
                    static_cast<float*>(kv_state.data()),
                    static_cast<float*>(score_state.data()),
                    static_cast<T*>(out.data()),
                    valid_tokens
                        ? static_cast<const int64_t*>(valid_tokens->data())
                        : nullptr,
                    output_positions
                        ? static_cast<int64_t*>(output_positions->data())
                        : nullptr);
        },
        "Moore KvCompressInfinilm");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore KvCompressInfinilm launch failed.");
  }

  void operator()(const std::vector<Tensor> kv_rows,
                  const std::vector<Tensor> score_rows, const Tensor ape,
                  const std::vector<int64_t> starts,
                  std::vector<Tensor> kv_states,
                  std::vector<Tensor> score_states, std::vector<Tensor> outputs,
                  std::vector<Tensor> position_rows) const override {
    for (size_t begin = 0; begin < kv_rows.size(); begin += 32) {
      moore_kv_compress_detail::Requests requests{};
      const auto count = std::min<size_t>(32, kv_rows.size() - begin);
      bool prefill = false, decode = false;
      size_t groups = 0;
      for (size_t i = 0; i < count; ++i) {
        const auto j = begin + i;
        requests.rows[i] = {
            static_cast<const float*>(kv_rows[j].data()),
            static_cast<const float*>(score_rows[j].data()),
            static_cast<float*>(kv_states[j].data()),
            static_cast<float*>(score_states[j].data()),
            outputs[j].data(),
            position_rows.empty()
                ? nullptr
                : static_cast<int64_t*>(position_rows[j].data()),
            kv_rows[j].size(0),
            static_cast<size_t>(kv_rows[j].stride(0)),
            static_cast<size_t>(score_rows[j].stride(0)),
            starts[j]};
        prefill |= kv_rows[j].size(0) > 128;
        decode |= kv_rows[j].size(0) <= 128;
        groups = std::max(groups, outputs[j].size(0));
      }
      const auto dim = outputs[begin].size(1);
      DispatchFunc<List<DataType::kBFloat16, DataType::kFloat32>>(
          outputs[begin].dtype(),
          [&](auto tag) {
            using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
            const auto run = [&](auto ratio_tag) {
              constexpr int ratio = decltype(ratio_tag)::value;
              const auto stream = static_cast<musaStream_t>(stream_);
              const auto* bias = static_cast<const float*>(ape.data());
              if (prefill) {
                if (groups)
                  moore_kv_compress_detail::PrefillMany<ratio, T>
                      <<<dim3(groups, (dim + 255) / 256, count), 256, 0,
                         stream>>>(requests, bias, dim);
                const auto elements = ratio * dim * (ratio == 4 ? 4 : 1);
                moore_kv_compress_detail::FinishMany<ratio>
                    <<<dim3((elements + 255) / 256, count), 256, 0, stream>>>(
                        requests, bias, dim);
              }
              if (decode)
                moore_kv_compress_detail::CompressMany<ratio, T>
                    <<<dim3((dim + 255) / 256, count), 256, 0, stream>>>(
                        requests, bias, dim);
            };
            if (ape.size(0) == 4)
              run(std::integral_constant<int, 4>{});
            else
              run(std::integral_constant<int, 128>{});
          },
          "Moore KvCompressInfinilm");
    }
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops

#endif
