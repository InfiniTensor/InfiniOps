if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "GroupedWeightedAddRmsNorm requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_grouped_weighted_add_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/grouped_weighted_add_rms_norm
  PRIVATE_HEADERS kernel.cuh ../common/direct_launch.cuh ../common/checked_context.cuh
  SOURCES grouped_weighted_add_rms_norm.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
