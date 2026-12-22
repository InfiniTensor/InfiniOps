if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon threshold_backward requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_threshold_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/threshold_backward SOURCES threshold_backward.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_threshold_backward)
