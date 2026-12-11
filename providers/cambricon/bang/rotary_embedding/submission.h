#pragma once

#include "launch.h"
#include <infini/ops/runtime.h>

#include "dispatcher.h"
#include "native/cambricon/data_type_.h"

#include <optional>

namespace infini::ops::cambricon {

struct RotaryHeads {
  std::size_t count;
  std::ptrdiff_t batch_stride, token_stride, head_stride;
};

struct RotaryGeometry {
  std::size_t tokens, sequence_length, width, offset;
  std::ptrdiff_t cache_stride;
  RotaryHeads query, key;
  bool is_neox, inverse;
};

class RotarySubmission {
public:
  explicit RotarySubmission(Device device) {
    (void)cnrtDeviceGetAttribute(&cluster_count_, cnrtAttrClusterCount, device.index());
    (void)cnrtDeviceGetAttribute(&core_per_cluster_, cnrtAttrMcorePerCluster, device.index());
  }

  void run(void *stream, const RotaryGeometry &layout, DataType query_type, DataType cache_type,
           const Tensor &positions, const Tensor &query, const std::optional<Tensor> &key,
           const Tensor &cache) const {
    if (layout.tokens == 0)
      return;
    const auto queue = static_cast<cnrtQueue_t>(stream);
    using Types = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>;
    DispatchFunc<Device::Type::kCambricon, Types, Types>(
        {query_type, cache_type},
        [&](auto query_tag, auto cache_tag) {
          using T = typename decltype(query_tag)::type;
          using Cache = typename decltype(cache_tag)::type;
          const auto launch = [&](const Tensor &tensor, const RotaryHeads &heads) {
            LaunchRotaryEmbeddingCambricon<T, Cache>(
                queue, core_per_cluster_, cluster_count_,
                static_cast<const std::int64_t *>(positions.data()),
                static_cast<T *>(const_cast<void *>(tensor.data())),
                static_cast<const Cache *>(cache.data()), layout.tokens,
                layout.sequence_length, heads.count, layout.width, layout.offset,
                heads.batch_stride, heads.token_stride, heads.head_stride,
                layout.cache_stride, layout.is_neox, layout.inverse);
          };
          launch(query, layout.query);
          if (key)
            launch(*key, layout.key);
        },
        "CambriconRotaryEmbedding::operator()");
  }

private:
  int core_per_cluster_ = 0;
  int cluster_count_ = 0;
};

} // namespace infini::ops::cambricon
