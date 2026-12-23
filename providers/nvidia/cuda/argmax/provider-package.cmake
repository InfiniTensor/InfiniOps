if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Argmax requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_ARGMAX_PINNED_OPS)
  set(INFINIOPS_NVIDIA_ARGMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA Argmax")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_argmax_native "${PROJECT_BINARY_DIR}/generated/nvidia-argmax-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_ARGMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_argmax_native}" "Argmax")

infiniops_add_provider_package(NAME nvidia_cuda_argmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS reduction/argmax
  SOURCES argmax.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_argmax_native}" LINK_LIBRARIES CUDA::cudart)
