if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Sigmoid requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_SIGMOID_PINNED_OPS)
  set(INFINIOPS_NVIDIA_SIGMOID_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA Sigmoid")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_sigmoid_native "${PROJECT_BINARY_DIR}/generated/nvidia-sigmoid-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_SIGMOID_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_sigmoid_native}" "Sigmoid")

infiniops_add_provider_package(NAME nvidia_cuda_sigmoid ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS activation/sigmoid
  SOURCES sigmoid.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_sigmoid_native}" LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_nvidia_cuda_sigmoid PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_nvidia_sigmoid_native}")
