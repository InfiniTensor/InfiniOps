include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")

# Pin the dispatch declaration in addition to the five Torch DSOs and
# HIP headers checked by the common linked_torch package.
set(_ln_header "${HYGON_LINKED_TORCH_ROOT}/include/ATen/ops/native_layer_norm_backward_cuda_dispatch.h")
file(SHA256 "${_ln_header}" _ln_hash)
if(NOT _ln_hash STREQUAL "09de1078c5d1b7afd73623b500abd8edd3f2518c645143a82bf451d3a8839f9c")
  message(FATAL_ERROR "Expected DTK 26.04 Torch 2.9 LayerNormBackward CUDA dispatch header")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ln_header}")
infiniops_hygon_linked_torch_provider(hygon_dtk_aten_layer_norm_backward
  backward.cc normalization/layer_norm_backward)
target_link_libraries(infiniops_package_hygon_dtk_aten_layer_norm_backward PRIVATE
  "${_hygon_dtk_hip_runtime}")
