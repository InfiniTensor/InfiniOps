if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA ReLU requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_RELU_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA ReLU")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_relu_native "${PROJECT_BINARY_DIR}/generated/nvidia-relu-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_RELU_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_relu_native}" "ReLU")

infiniops_add_provider_package(NAME nvidia_cuda_relu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/relu
  SOURCES relu.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS ../plan_metadata.h native-source.sha256 ../../../common/cuda_style/metadata.h
    ../../../common/cuda_style/relu/submission.h
  INCLUDE_DIRS "${_relu_native}" LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
set_property(TARGET infiniops_package_nvidia_cuda_relu PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_relu_native}")
