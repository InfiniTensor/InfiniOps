if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "ProjectedSigmoidMix requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_projected_sigmoid_mix ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/projected_sigmoid_mix
  PRIVATE_HEADERS kernel.cuh ../common/direct_launch.cuh ../common/checked_context.cuh ../common/load_packed.cuh
  SOURCES projected_sigmoid_mix.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
