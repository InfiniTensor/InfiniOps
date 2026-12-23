if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Fill requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_FILL_PINNED_OPS)
  set(INFINIOPS_NVIDIA_FILL_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA Fill kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_fill_native "${PROJECT_BINARY_DIR}/generated/nvidia-fill-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_FILL_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_fill_native}" "Fill")

infiniops_add_provider_package(NAME nvidia_cuda_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS creation/fill
  SOURCES fill.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS ../../../common/cuda_style/pointwise_layout.h ../../../common/cuda_style/fill/domain.h ../plan_metadata.h native-source.sha256 ../../../common/cuda_style/metadata.h
    ../../../common/cuda_style/fill/submission.h
  INCLUDE_DIRS "${_nvidia_fill_native}" LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
