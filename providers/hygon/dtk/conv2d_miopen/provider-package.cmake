if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "MIOpen Conv2d requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/HostCompiler.cmake")
if(NOT HYGON_DTK_MIOPEN_ROOT OR
   NOT EXISTS "${HYGON_DTK_MIOPEN_ROOT}/include/miopen/miopen.h" OR
   NOT EXISTS "${HYGON_DTK_MIOPEN_ROOT}/lib/libMIOpen.so")
  message(FATAL_ERROR "Set HYGON_DTK_MIOPEN_ROOT to the DTK MIOpen SDK")
endif()
infiniops_add_provider_package(NAME hygon_dtk_conv2d_miopen ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/conv2d SOURCES conv2d.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" "${HYGON_DTK_MIOPEN_ROOT}/include"
  LINK_LIBRARIES CUDA::cudart "${HYGON_DTK_MIOPEN_ROOT}/lib/libMIOpen.so")
infiniops_hygon_linked_host_compiler(infiniops_package_hygon_dtk_conv2d_miopen)
