if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA MSE requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_mse ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS loss/mse
  SOURCES mse.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_nvidia_cuda_mse PROPERTY INFINIOPS_REQUIRED_TEST_SUITES nvidia=loss/mse)
