find_package(CUDAToolkit REQUIRED)
infiniops_add_provider_package(NAME example_composed_rms
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX CUDA_RUNTIME nvidia
  LINK_LIBRARIES CUDA::cudart)
