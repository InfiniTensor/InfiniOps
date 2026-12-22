infiniops_add_provider_package(NAME nvidia_cuda_vision_pooling ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/max_pool2d spatial/avg_pool2d
  SOURCES vision_pooling.cc kernel.cu LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
