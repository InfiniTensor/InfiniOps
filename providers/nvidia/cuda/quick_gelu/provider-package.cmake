if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA QuickGelu requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_QUICK_GELU_PINNED_OPS "" CACHE PATH
  "Fixed InfiniOps source for NVIDIA QuickGelu's view validation")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_quick_gelu_native "${PROJECT_BINARY_DIR}/generated/nvidia-quick-gelu-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_QUICK_GELU_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_quick_gelu_native}" "QuickGelu")

infiniops_add_provider_package(NAME nvidia_cuda_quick_gelu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS activation/quick_gelu
  SOURCES quick_gelu.cu kernel.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_quick_gelu_native}" LINK_LIBRARIES CUDA::cudart)
