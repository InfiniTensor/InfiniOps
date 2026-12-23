if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA packed SiLU requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_SILU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA SiLU kernel")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_silu_native "${PROJECT_BINARY_DIR}/generated/nvidia-silu-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_SILU_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_silu_native}" "SiLU")

infiniops_add_provider_package(NAME nvidia_cuda_silu_and_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS activation/silu_and_mul
  SOURCES silu_and_mul.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_silu_native}"
  LINK_LIBRARIES CUDA::cudart)
