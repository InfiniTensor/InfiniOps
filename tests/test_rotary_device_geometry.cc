#include "common/cuda_style/rotary_embedding/geometry.h"

#include <type_traits>

using infini::ops::cuda_style::RotaryGeometry;
using infini::ops::cuda_style::RotaryHeads;

static_assert(std::is_standard_layout_v<RotaryHeads>);
static_assert(std::is_trivially_copyable_v<RotaryHeads>);
static_assert(std::is_standard_layout_v<RotaryGeometry>);
static_assert(std::is_trivially_copyable_v<RotaryGeometry>);

int main() {}
