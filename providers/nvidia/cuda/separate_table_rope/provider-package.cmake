if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA separate-table RoPE requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_SEPARATE_TABLE_ROPE_PINNED_OPS "" CACHE PATH
  "Fixed InfiniOps source for NVIDIA separate-table RoPE")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_separate_rope_native "${PROJECT_BINARY_DIR}/generated/nvidia-separate-rope-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_SEPARATE_TABLE_ROPE_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_separate_rope_native}" "SeparateTableRope")

infiniops_add_provider_package(NAME nvidia_cuda_separate_table_rope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS position/separate_table_rope
  SOURCES separate_table_rope.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_separate_rope_native}" LINK_LIBRARIES CUDA::cudart)
