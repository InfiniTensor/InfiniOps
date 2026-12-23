if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA LayerNorm requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_LAYER_NORM_PINNED_OPS "" CACHE PATH
  "Fixed InfiniOps source for NVIDIA LayerNorm's view validation")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_layer_norm_native "${PROJECT_BINARY_DIR}/generated/nvidia-layer-norm-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_LAYER_NORM_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_layer_norm_native}" "LayerNorm")

infiniops_add_provider_package(NAME nvidia_cuda_layer_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS normalization/layer_norm
  SOURCES layer_norm.cu kernel.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_layer_norm_native}" LINK_LIBRARIES CUDA::cudart)
