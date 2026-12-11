if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA RMSNorm requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_RMS_PINNED_OPS)
  set(INFINIOPS_NVIDIA_RMS_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA RMSNorm kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_rms_native "${PROJECT_BINARY_DIR}/generated/nvidia-rms-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_RMS_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_rms_native}" "RMSNorm")

infiniops_add_provider_package(NAME nvidia_cuda_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm
  SOURCES rms_norm.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_rms_native}"
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_nvidia_cuda_rms_norm PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_nvidia_rms_native}")
