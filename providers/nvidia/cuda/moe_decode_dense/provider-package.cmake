if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "MoeDecodeDense requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_moe_decode_dense ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS moe/moe_decode_dense
  PRIVATE_HEADERS kernel.cuh ../common/direct_launch.cuh ../common/checked_context.cuh ../common/load_packed.cuh
  SOURCES moe_decode_dense.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
