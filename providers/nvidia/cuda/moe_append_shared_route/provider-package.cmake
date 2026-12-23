if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "MoeAppendSharedRoute requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_moe_append_shared_route ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS moe/moe_append_shared_route
  PRIVATE_HEADERS kernel.cuh ../common/direct_launch.cuh ../common/checked_context.cuh
  SOURCES moe_append_shared_route.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
