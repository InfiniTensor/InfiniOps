if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA GELU requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_GELU_PINNED_OPS)
  set(INFINIOPS_NVIDIA_GELU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA GELU")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_gelu_native "${PROJECT_BINARY_DIR}/generated/nvidia-gelu-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_GELU_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_gelu_native}" "GELU")

infiniops_add_provider_package(NAME nvidia_cuda_gelu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../../../common/cuda_style/pointwise_layout.h
    ../../../common/cuda_style/unary/submission.h ../../../common/cuda_style/gelu/submission.h
  REQUIRES_CONTRACTS activation/gelu
  SOURCES gelu.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_gelu_native}" LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_nvidia_cuda_gelu PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_nvidia_gelu_native}")
