if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Softmax requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_SOFTMAX_PINNED_OPS)
  set(INFINIOPS_NVIDIA_SOFTMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA Softmax")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_softmax_native "${PROJECT_BINARY_DIR}/generated/nvidia-softmax-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_SOFTMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_softmax_native}" "Softmax")

infiniops_add_provider_package(NAME nvidia_cuda_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256 ../plan_metadata.h ../../../common/cuda_style/metadata.h ../../../common/cuda_style/softmax/domain.h
    ../../../common/cuda_style/softmax/submission.h
  REQUIRES_CONTRACTS reduction/softmax
  SOURCES softmax.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_softmax_native}" LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
set_property(TARGET infiniops_package_nvidia_cuda_softmax PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_nvidia_softmax_native}")
