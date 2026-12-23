if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Cast requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_CAST_PINNED_OPS)
  set(INFINIOPS_NVIDIA_CAST_PINNED_OPS "" CACHE PATH "Fixed InfiniOps inputs for NVIDIA Cast")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_cast_native "${PROJECT_BINARY_DIR}/generated/nvidia-cast-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_CAST_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_cast_native}" "Cast")

infiniops_add_provider_package(NAME nvidia_cuda_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS conversion/cast
  SOURCES cast.cu PRIVATE_HEADERS ../../../common/cuda_style/mask_cast/convert.cuh submission.h native-source.sha256
  LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_cast_native}" LINK_LIBRARIES CUDA::cudart)
