#pragma once

namespace infini::ops::fi {
struct RotaryEmbedding {
  using Op = contracts::RotaryEmbedding;
  static constexpr bool pure = false;
  static DataType dtype(const Op::Args &a) { return a.query.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &v) {
    const auto d = v.head_size;
    // Interleaved kernels can read a full cache vector at half-vector
    // offsets. The public table does not guarantee tail padding.
    if (!a.key || !v.is_neox || v.inverse || v.rope_dim_offset ||
        a.cos_sin_cache.dtype() != DataType::kFloat32 ||
        (d != 64 && d != 128 && d != 256 && d != 512) ||
        a.cos_sin_cache.size(-1) != static_cast<std::size_t>(d))
      return Support::No("FlashInfer packed RoPE needs Q, K, forward full NeoX heads and FP32 table");
    if ((a.query.numel() + a.key->numel()) / a.positions.numel() / d > 65535)
      return Support::No("FlashInfer packed RoPE exceeds CUDA head grid limits");
    return Support::Yes();
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    const uint32_t d = v.head_size, n = a.positions.numel();
    const auto qs = a.query.numel() / n, ks = a.key->numel() / n;
    auto *q = ptr<T>(a.query), *k = ptr<T>(*a.key);
    check(flashinfer::BatchQKApplyRotaryPosIdsCosSinCache(
        q, k, q, k, ptr<float>(a.cos_sin_cache), ptr<int64_t>(a.positions), n,
        qs / d, ks / d, d, d, qs, d, ks, d, qs, d, ks, d, false, stream));
  }
};
} // namespace infini::ops::fi
