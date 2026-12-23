if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon optimizer pointwise requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_optimizer_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/mul_scalar arithmetic/sqrt arithmetic/lerp_scalar arithmetic/addcmul_scalar arithmetic/addcdiv_scalar
  SOURCES optimizer_pointwise.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_optimizer_pointwise)
