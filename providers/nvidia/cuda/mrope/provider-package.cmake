if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA MRoPE requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_MROPE_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA MRoPE")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_mrope_native "${PROJECT_BINARY_DIR}/generated/nvidia-mrope-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_MROPE_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_mrope_native}" "MRoPE")

infiniops_add_provider_package(NAME nvidia_cuda_mrope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS position/mrope
  SOURCES mrope.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_mrope_native}" LINK_LIBRARIES CUDA::cudart)
