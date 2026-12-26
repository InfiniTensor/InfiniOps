#pragma once

namespace {
template<int Count> struct alignas(2 * Count) Pack {
  BFloat value[Count];
};

template<int Count, bool Packed>
__device__ Pack<Count> load_pack(const BFloat *p) {
  Pack<Count> result;
  if constexpr (Packed) {
    __builtin_memcpy(&result, __builtin_assume_aligned(p, alignof(Pack<Count>)), sizeof(result));
  } else {
#pragma unroll
    for (int i = 0; i < Count; ++i) result.value[i] = p[i];
  }
  return result;
}

// The contract validates dimensions and Native::supports bounds M*N*K.
// Do not narrow strides; padded views must remain on the generic path.
struct RankEight {
  enum class Path { Generic, Project, Gradient, Expand };
  Path path = Path::Generic;
  int m = 0, k = 0, n = 0;
  bool column = false;

  RankEight(const contracts::Gemm::Args &args, const contracts::Gemm::Attrs &attrs) {
    for (const Tensor *t : {&args.a, &args.b, &args.y})
      if (t->ndim() != 2 || t->dtype() != DataType::kBFloat16) return;
    if (!args.y.IsContiguous()) return;
    const int ta = attrs.trans_a.value_or(0), tb = attrs.trans_b.value_or(0);
    m = args.y.size(0);
    n = args.y.size(1);
    k = args.a.size(ta ? 0 : 1);
    const bool ar = args.a.stride(ta) == k && args.a.stride(1 - ta) == 1;
    const bool ac = args.a.stride(ta) == 1 && args.a.stride(1 - ta) == m;
    const bool br = args.b.stride(tb) == n && args.b.stride(1 - tb) == 1;
    const bool bc = args.b.stride(tb) == 1 && args.b.stride(1 - tb) == k;
    const auto wide = [](int d) { return d == 2560 || d == 5120; };
    if (ar && (br || bc) && n == 8 && (wide(k) || k == 17408)) {
      path = Path::Project;
      column = bc;
    } else if (ac && br && n == 8 && wide(m)) {
      path = Path::Gradient;
    } else if (ar && bc && k == 8 && wide(n)) {
      path = Path::Expand;
    }
  }
};
} // namespace
