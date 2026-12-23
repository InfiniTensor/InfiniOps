if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA rotary embedding requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_ROTARY_PINNED_OPS)
  set(INFINIOPS_NVIDIA_ROTARY_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA packed rotary kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_rotary_native "${PROJECT_BINARY_DIR}/generated/nvidia-rotary-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_ROTARY_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_rotary_native}" "RotaryEmbedding")

infiniops_add_provider_package(NAME nvidia_cuda_rotary_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS position/rotary_embedding
  SOURCES rotary_embedding.cc submission.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_rotary_native}" LINK_LIBRARIES CUDA::cudart)
