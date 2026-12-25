if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "BlockDepthwiseConv1dSilu requires the nvidia InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_sdk_root "${PROJECT_BINARY_DIR}/generated/nvidia_cuda_block_depthwise_conv1d_silu")
get_filename_component(_sdk_manifest "${CMAKE_CURRENT_LIST_DIR}/../common/direct-inputs.sha256" ABSOLUTE)
infiniops_stage_cuda_style_inputs("" "${_sdk_manifest}"
  "${_sdk_root}" "BlockDepthwiseConv1dSilu")
infiniops_add_provider_package(NAME nvidia_cuda_block_depthwise_conv1d_silu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/block_depthwise_conv1d_silu
  SOURCES block_depthwise_conv1d_silu.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS
    ../../../common/cuda_style/block_depthwise_conv1d_silu/kernel.cuh
    ../../../common/cuda_style/block_depthwise_conv1d_silu/submission.h
    ../../../common/cuda_style/direct_plan.h
    ../common/direct-inputs.sha256
    ../../../common/cuda_style/PinnedInputs.cmake
    ../common/active_stream.h
    ../common/direct_stream.h
  INCLUDE_DIRS "${_sdk_root}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
