if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CloverBlockConv1d requires the nvidia InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_sdk_root "${PROJECT_BINARY_DIR}/generated/nvidia_cuda_clover_block_conv1d")
get_filename_component(_sdk_manifest "${CMAKE_CURRENT_LIST_DIR}/../common/direct-inputs.sha256" ABSOLUTE)
infiniops_stage_cuda_style_inputs("" "${_sdk_manifest}"
  "${_sdk_root}" "CloverBlockConv1d")
infiniops_add_provider_package(NAME nvidia_cuda_clover_block_conv1d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/clover_block_conv1d
  SOURCES clover_block_conv1d.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS
    ../../../common/cuda_style/clover_block_conv1d/kernel.cuh
    ../../../common/cuda_style/clover_block_conv1d/submission.h
    ../../../common/cuda_style/direct_plan.h
    ../common/direct-inputs.sha256
    ../../../common/cuda_style/PinnedInputs.cmake
    ../common/active_stream.h
    ../common/direct_stream.h
  INCLUDE_DIRS "${_sdk_root}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
