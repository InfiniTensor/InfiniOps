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
if(INFINIOPS_ENABLE_TUNING)
  set(_blocks 128 256)
  foreach(_block IN LISTS _blocks)
    set_property(TARGET infiniops_package_nvidia_cuda_rms_norm APPEND PROPERTY
      INFINIOPS_TUNING_IDS "nvidia.cuda.rms_norm.b${_block}")
    set_property(TARGET infiniops_package_nvidia_cuda_rms_norm APPEND PROPERTY
      INFINIOPS_RECYCLABLE_PLAN_IDS "nvidia.cuda.rms_norm.b${_block}")
  endforeach()
  list(JOIN _blocks "," _block_list)
  file(CONFIGURE OUTPUT "${_nvidia_rms_native}/block_variants.h"
    CONTENT "#define INFINIOPS_RMS_BLOCK_VARIANTS @_block_list@\n" @ONLY)
  target_compile_definitions(infiniops_package_nvidia_cuda_rms_norm PRIVATE
    INFINIOPS_RMS_ENABLE_VARIANTS=1)
endif()
set_property(TARGET infiniops_package_nvidia_cuda_rms_norm PROPERTY
  INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR "${_nvidia_rms_native}")

if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_nvidia_cuda_rms_norm PROPERTY INFINIOPS_TUNING_TARGET ../../tuning_target.h)
  set_property(TARGET infiniops_package_nvidia_cuda_rms_norm PROPERTY INFINIOPS_TUNING_CAPTURE ON)
endif()
