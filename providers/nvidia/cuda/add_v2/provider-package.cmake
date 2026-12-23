if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA AddV2 requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_ADD_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA Add kernel")
set(_nvidia_add_pinned_ops "${INFINIOPS_NVIDIA_ADD_PINNED_OPS}")
if(NOT _nvidia_add_pinned_ops)
  set(_nvidia_add_pinned_ops "${_profile_nvidia_add_pinned_ops}")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_nvidia_add_native "${PROJECT_BINARY_DIR}/generated/nvidia-add-fixed")
infiniops_stage_cuda_style_inputs("${_nvidia_add_pinned_ops}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_add_native}" "Add")

infiniops_add_provider_package(NAME nvidia_cuda_add_v2 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/add_v2
  SOURCES add_v2.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS ../plan_metadata.h native-source.sha256 ../../../common/cuda_style/metadata.h
    ../../../common/cuda_style/add/submission.h ../../../common/cuda_style/binary/submission.h
  INCLUDE_DIRS "${_nvidia_add_native}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)

# The Tensor recipe consumes the same pinned kernel include as this package.
set_property(TARGET infiniops_package_nvidia_cuda_add_v2 PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_nvidia_add_native}")
