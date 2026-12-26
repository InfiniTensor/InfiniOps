if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon MaxDim requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_max_dim ROOT "${CMAKE_CURRENT_LIST_DIR}"
 REQUIRES_CONTRACTS reduction/max_dim SOURCES max_dim.cc LANGUAGES CXX CUDA_RUNTIME dtk
 INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_max_dim)
