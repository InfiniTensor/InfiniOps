if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon rotary cache requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_rotary_cache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS position/rotary_cache SOURCES rotary_cache.cc
  LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_rotary_cache)
