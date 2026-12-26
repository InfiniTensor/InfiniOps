if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Copy requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Copy requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_COPY_PINNED_OPS)
  set(INFINIOPS_METAX_COPY_PINNED_OPS "" CACHE PATH "Source of the fixed InfiniOps MetaX Copy kernel")
endif()
set(_metax_copy_input "${INFINIOPS_METAX_COPY_PINNED_OPS}")
if(NOT IS_ABSOLUTE "${_metax_copy_input}" OR NOT IS_DIRECTORY "${_metax_copy_input}/src")
  message(FATAL_ERROR "Set INFINIOPS_METAX_COPY_PINNED_OPS to the fixed InfiniOps source snapshot")
endif()

# Device kernel and runtime helpers from 1ca4777610d77e9063fffdb975ab35da8466104d.
# Compile only the verified closure, with no base operator or legacy headers.
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" _metax_copy_manifest)
set(_metax_copy_native "${PROJECT_BINARY_DIR}/generated/metax-copy-fixed")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256")
foreach(_record IN LISTS _metax_copy_manifest)
  string(REPLACE " " ";" _fields "${_record}")
  list(GET _fields 0 _expected)
  list(GET _fields 1 _relative)
  set(_input "${_metax_copy_input}/src/${_relative}")
  file(SHA256 "${_input}" _actual)
  if(NOT _actual STREQUAL _expected)
    message(FATAL_ERROR "Fixed MetaX Copy source hash mismatch: ${_relative}")
  endif()
  configure_file("${_input}" "${_metax_copy_native}/${_relative}" COPYONLY)
endforeach()

infiniops_add_provider_package(NAME metax_native_copy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/copy
  SOURCES copy.cc LANGUAGES CXX CUDA_RUNTIME maca
  PRIVATE_HEADERS
    ../../../common/copy/direct_copy.h ../../../common/copy/transfer.h
    native-source.sha256 launch.h execution.h head_slice.cuh ../../maca/common/primary_handle.h
    ../../../common/copy/inline_layout.h
    ../../../common/cuda_style/copy/inline.cuh
    ../../../common/copy/rows.h
    ../../../common/cuda_style/copy/rows.cuh
  INCLUDE_DIRS "${_metax_copy_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_native_copy PRIVATE -x maca -std=c++17)
