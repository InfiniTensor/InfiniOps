#pragma once

#include <cstdlib>
#include <cstddef>
#include <cstdint>

namespace infini::ops::hygon_flash_mla {

struct Pages {
  const void* data;
  const int32_t* indices;
  const int32_t* lengths;
  int blocks;
  int page_tokens;
  int page_stride;
  int index_width;
};

struct Arguments {
  const void* query;
  const float* sink;
  void* output;
  void* workspace;
  size_t workspace_bytes;
  void* stream;
  int rows;
  int heads;
  int partitions;
  float scale;
  Pages swa;
  Pages extra;
};

inline constexpr int kMaxScheduleRows = 64;
inline int partition_capacity(int partitions, int rows, int64_t swa, int64_t extra) {
    if (rows > 16) {
        const char* all = std::getenv("INFINIOPS_DSV4_MLA_ALL_SPLITS");
        if (!all || all[0]!='1' || all[1]!=0 || swa!=128 || extra<0 || extra>512 ||
            rows>kMaxScheduleRows || partitions<=0) return partitions;
        // SWA, C128 and C4 need different capacities. Keep schedule producers
        // and consumers in agreement. At most 64*10 = 640 entries of 32 B.
        const int logical = rows*(2+(extra+63)/64);
        return partitions<logical ? logical : partitions;
    }
    // 128 SWA and 512 C4 positions, one split per 64 entries; 16*10=160.
    // Extra grid partitions need no extra physical CU. The scheduler and
    // operator agree on the same capacity, and use the same ABI storage.
    return rows>8 && partitions>0 && partitions<rows*10 ? rows*10 : partitions;
}
inline constexpr int kMaxSchedulePartitions = 1024;
inline constexpr size_t kScheduleStorageBytes =
    32 * kMaxSchedulePartitions + 64;

inline size_t scheduled_workspace_bytes(size_t rows, size_t partitions) {
  constexpr size_t heads = 64, dim = 512;
  const size_t queries = rows * heads;
  const size_t splits = (rows + partitions) * heads;
  // Each allocation in the bridge starts at a 256-byte boundary.
  return 6 * 256 + queries * dim * 4 + queries * 4 + splits * (dim + 1) * 4 +
         heads * 4;
}

inline size_t workspace_bytes(size_t rows, size_t partitions) {
  return scheduled_workspace_bytes(rows, partitions) + 2 * 256 +
         partitions * 32 + (rows + 1) * 4;
}

void run(const Arguments& args);
void prepare_schedule(int rows, int partitions, int swa_width, int extra_width,
                      const int32_t* swa_lengths, const int32_t* extra_lengths,
                      void* schedule, void* stream);
void run_with_schedule(const Arguments& args, const void* schedule);

}  // namespace infini::ops::hygon_flash_mla
