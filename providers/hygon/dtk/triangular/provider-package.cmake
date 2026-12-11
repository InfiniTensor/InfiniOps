if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Triu and Tril require the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")

set(HYGON_TRIANGULAR_SHARED_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../common/triangular"
  CACHE PATH "Private source headers for the shared triangular implementation")
foreach(_header metadata.h device_kernel.cuh)
  if(NOT EXISTS "${HYGON_TRIANGULAR_SHARED_ROOT}/${_header}"
      OR IS_DIRECTORY "${HYGON_TRIANGULAR_SHARED_ROOT}/${_header}")
    message(FATAL_ERROR "Hygon is missing shared triangular header: ${HYGON_TRIANGULAR_SHARED_ROOT}/${_header}")
  endif()
endforeach()
infiniops_add_provider_package(NAME hygon_dtk_triangular ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/triu movement/tril
  SOURCES triangular.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${HYGON_TRIANGULAR_SHARED_ROOT}"
  LINK_LIBRARIES CUDA::cudart)
set_property(TARGET infiniops_package_hygon_dtk_triangular
  PROPERTY INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${HYGON_TRIANGULAR_SHARED_ROOT}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_triangular)
