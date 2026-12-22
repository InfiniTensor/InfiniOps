if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA FusedAddRmsNorm requires the NVIDIA InfiniRT SDK")
endif()
set(INFINIOPS_NVIDIA_FUSED_ADD_RMS_NORM_PINNED_OPS "" CACHE PATH
  "Fixed InfiniOps source for NVIDIA fused residual RMS")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_fused_rms_native "${PROJECT_BINARY_DIR}/generated/nvidia-fused-add-rms-norm-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_FUSED_ADD_RMS_NORM_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_fused_rms_native}" "FusedAddRmsNorm")

set(_selection_headers "")
if(INFINIOPS_ENABLE_TUNING)
  set(_selection_headers PRIVATE_HEADERS
    native-source.sha256
    ../../../common/cuda_style/fused_add_rms_norm/submission.h
    ../../../common/cuda_style/fused_add_rms_norm/qualification.h)
endif()
infiniops_add_provider_package(NAME nvidia_cuda_fused_add_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  ${_selection_headers}
  REQUIRES_CONTRACTS normalization/fused_add_rms_norm
  SOURCES fused_add_rms_norm.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_fused_rms_native}" LINK_LIBRARIES CUDA::cudart)

if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_nvidia_cuda_fused_add_rms_norm PROPERTY INFINIOPS_TUNING_CAPTURE ON)
endif()
