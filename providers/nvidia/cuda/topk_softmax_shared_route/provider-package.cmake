if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "TopkSoftmaxSharedRoute requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_topk_softmax_shared_route ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS moe/topk_softmax_shared_route
  PRIVATE_HEADERS kernel.cuh ../common/direct_launch.cuh ../common/checked_context.cuh
  SOURCES topk_softmax_shared_route.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
