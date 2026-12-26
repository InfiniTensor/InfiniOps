#pragma once

#include "launch.h"
#include <infini/ops/runtime.h>

#include "dispatcher.h"
#include "native/cambricon/data_type_.h"

#include <optional>

namespace infini::ops::cambricon {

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
    const auto tiled = [&](const RotaryHeads &heads) {
      return heads.count >= 2 && heads.count <= 32 && heads.count % 2 == 0 &&
             heads.head_stride >= static_cast<std::ptrdiff_t>(layout.width) &&
             heads.head_stride <= INT32_MAX / (2 * static_cast<int>(heads.count)) &&
             heads.head_stride % 64 == 0;
    };
    if (core_per_cluster_ == 4 && cluster_count_ == 8 &&
        query_type == DataType::kBFloat16 &&
        (cache_type == DataType::kBFloat16 || cache_type == DataType::kFloat32) &&
        (layout.is_neox || layout.width == 128) && layout.tokens >= 32 && layout.tokens <= INT32_MAX - 32 &&
        (layout.width == 64 || layout.width == 128 || layout.width == 256) &&
        tiled(layout.query) && (!key || tiled(layout.key))) {
      rotate_tokens(queue, layout, static_cast<const std::int64_t *>(positions.data()),
                    const_cast<void *>(query.data()), key ? const_cast<void *>(key->data()) : nullptr,
                    cache.data(), cache_type == DataType::kFloat32);
      return;
    }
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
