if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "PlePagedDepthwiseConv1d requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_ple_paged_depthwise_conv1d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/ple_paged_depthwise_conv1d
  PRIVATE_HEADERS kernel.cuh ../common/direct_launch.cuh ../common/checked_context.cuh
  SOURCES ple_paged_depthwise_conv1d.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
