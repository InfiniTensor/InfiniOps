if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CloverLiveMask requires the nvidia InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_sdk_root "${PROJECT_BINARY_DIR}/generated/nvidia_cuda_clover_live_mask")
get_filename_component(_sdk_manifest "${CMAKE_CURRENT_LIST_DIR}/../common/direct-inputs.sha256" ABSOLUTE)
infiniops_stage_cuda_style_inputs("" "${_sdk_manifest}"
  "${_sdk_root}" "CloverLiveMask")
infiniops_add_provider_package(NAME nvidia_cuda_clover_live_mask ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/clover_live_mask
  SOURCES clover_live_mask.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS
    ../../../common/cuda_style/clover_live_mask/kernel.cuh
    ../../../common/cuda_style/clover_live_mask/submission.h
    ../../../common/cuda_style/direct_plan.h
    ../common/direct-inputs.sha256
    ../../../common/cuda_style/PinnedInputs.cmake
    ../common/active_stream.h
    ../common/direct_stream.h
  INCLUDE_DIRS "${_sdk_root}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
