if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Copy requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_COPY_PINNED_OPS)
  set(INFINIOPS_NVIDIA_COPY_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA Copy kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_copy_native "${PROJECT_BINARY_DIR}/generated/nvidia-copy-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_COPY_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_copy_native}" "Copy")

infiniops_add_provider_package(NAME nvidia_cuda_copy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/copy
  SOURCES copy.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS shared_metadata.h native-source.sha256
    ../../../common/weak_resource_cache.h ../../../common/cuda_style/copy/submission.h
  INCLUDE_DIRS "${_nvidia_copy_native}" "${CMAKE_CURRENT_LIST_DIR}/../../.."
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
