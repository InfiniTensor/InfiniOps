#pragma once
#include <mcr/mc_runtime.h>
#include <cstdint>
__device__ inline bool normalize_index_pair(std::int64_t &row,std::int64_t &col,std::int64_t height,std::int64_t width){
 if(row < -height || row >= height || col < -width || col >= width)return false;
 if(row < 0)row += height;
 if(col < 0)col += width;
 return true;
}
