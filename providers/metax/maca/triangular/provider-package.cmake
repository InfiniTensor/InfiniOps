if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Triu/Tril requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Triu/Tril requires an explicitly selected mxcc CXX toolchain")
endif()

set(_metax_triangular_common "${CMAKE_CURRENT_LIST_DIR}/../../../common/triangular")
foreach(_header metadata.h device_kernel.cuh)
  if(NOT EXISTS "${_metax_triangular_common}/${_header}")
    message(FATAL_ERROR "MetaX Triu/Tril is missing the shared triangular header: ${_header}")
  endif()
endforeach()
infiniops_add_provider_package(NAME metax_maca_triangular ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/triu movement/tril
  PRIVATE_HEADERS submission.h ../../../common/triangular/device_kernel.cuh ../../../common/triangular/metadata.h
  SOURCES triangular.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_triangular_common}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_triangular PRIVATE -x maca -std=c++17)
