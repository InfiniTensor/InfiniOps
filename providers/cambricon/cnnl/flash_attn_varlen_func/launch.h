#pragma once
#include <cnrt.h>
#include <cstdint>

struct CambriconPagedView {
  const std::uint16_t *data;
  std::int64_t block, token, head;
};

cnrtRet_t cambricon_pack_kv(CambriconPagedView k, CambriconPagedView v,
                             void *keys, void *values, const std::int32_t *prefix,
                             const std::int32_t *table, int batch, int columns,
                             int page, int heads, int width, cnrtQueue_t queue);
