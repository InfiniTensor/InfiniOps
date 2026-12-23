#pragma once

#include <cnrt.h>
#include <cstddef>

namespace infini::ops {

inline constexpr std::size_t kAddPackedRank = 8;

// Broadcasted inputs use zero strides in the output's logical coordinate space.
// This trivially copyable value is marshalled by the kernel launch itself.
struct AddMapping {
  std::size_t shape[kAddPackedRank]{};
  std::ptrdiff_t out[kAddPackedRank]{};
  std::ptrdiff_t input[kAddPackedRank]{};
  std::ptrdiff_t other[kAddPackedRank]{};
  int rank = 0;
  bool out_contiguous = false;
};

template <class T>
void AddMappedUnion(int core_per_cluster, int cluster_count, cnrtQueue_t queue,
                    const void *input, const void *other, void *out,
                    std::size_t elements, const AddMapping &mapping,
                    bool dense, double alpha);

template <class T>
void AddUnion(void *workspace, int core_per_cluster, int cluster_count,
              cnrtQueue_t queue, const void *input, const void *other,
              void *out, const std::size_t *out_shape, const std::ptrdiff_t *out_strides,
              const std::size_t *input_shape, const std::ptrdiff_t *input_strides,
              const std::size_t *other_shape, const std::ptrdiff_t *other_strides,
              std::size_t elements, int rank, bool fast_path, bool out_contiguous,
              double alpha);

} // namespace infini::ops
