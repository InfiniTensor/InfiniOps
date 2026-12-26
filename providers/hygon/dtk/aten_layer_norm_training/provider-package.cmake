include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")

# Pin the dispatch declaration in addition to the five Torch DSOs and
# HIP headers checked by the common linked_torch package.
set(_ln_header "${HYGON_LINKED_TORCH_ROOT}/include/ATen/ops/native_layer_norm_cuda_dispatch.h")
file(SHA256 "${_ln_header}" _ln_hash)
if(NOT _ln_hash STREQUAL "76bd1bb45bd51b08efd9fe5721c7a0699a9eb850b1a648d585b365fa82ebdfa7")
  message(FATAL_ERROR "Expected DTK 26.04 Torch 2.9 LayerNorm CUDA dispatch header")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ln_header}")
infiniops_hygon_linked_torch_provider(hygon_dtk_aten_layer_norm_training
  layer_norm.cc normalization/layer_norm_training)
target_link_libraries(infiniops_package_hygon_dtk_aten_layer_norm_training PRIVATE
  "${_hygon_dtk_hip_runtime}")
