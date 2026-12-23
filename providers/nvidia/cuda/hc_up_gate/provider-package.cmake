if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "HcUpGate requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_hc_up_gate ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/hc_up_gate
  PRIVATE_HEADERS kernel.cuh ../common/direct_launch.cuh ../common/checked_context.cuh ../common/load_packed.cuh
  SOURCES hc_up_gate.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
