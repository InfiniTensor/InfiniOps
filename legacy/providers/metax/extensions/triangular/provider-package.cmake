# The outer build owns the MACA compiler, InfiniRT and C++ ABI.
if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_triu_compat "${InfiniOps_ENABLE_LM_COMPAT}")
  set(_metax_triu_abi "${InfiniOps_LIBSTDCXX_ABI}")
else()
  set(_metax_triu_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
  set(_metax_triu_abi "${INFINIOPS_LIBSTDCXX_ABI}")
endif()
if(NOT _metax_triu_compat OR NOT _metax_triu_abi STREQUAL "1"
    OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "MetaX Triu requires the Linux LM compatibility recipe with libstdc++ ABI 1")
endif()
set(METAX_TRIANGULAR_SHARED_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/common/triangular"
  CACHE PATH "Private source headers for the shared triangular implementation")
set(METAX_TRIANGULAR_SUBMISSION_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/triangular"
  CACHE PATH "Private MACA triangular submission header")
foreach(_header metadata.h device_kernel.cuh)
  if(NOT EXISTS "${METAX_TRIANGULAR_SHARED_ROOT}/${_header}"
      OR IS_DIRECTORY "${METAX_TRIANGULAR_SHARED_ROOT}/${_header}")
    message(FATAL_ERROR "MetaX Triu is missing shared source header: ${METAX_TRIANGULAR_SHARED_ROOT}/${_header}")
  endif()
endforeach()
if(NOT EXISTS "${METAX_TRIANGULAR_SUBMISSION_ROOT}/submission.h")
  message(FATAL_ERROR "MetaX Triu is missing the shared MACA submission header")
endif()

if(NOT METAX_TRIANGULAR_SDK_ROOT)
  if(METAX_LINKED_SDK_ROOT)
    set(METAX_TRIANGULAR_SDK_ROOT "${METAX_LINKED_SDK_ROOT}")
  elseif(InfiniRT_METAX_ROOT)
    set(METAX_TRIANGULAR_SDK_ROOT "${InfiniRT_METAX_ROOT}")
  else()
    set(METAX_TRIANGULAR_SDK_ROOT "/opt/maca")
  endif()
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${METAX_TRIANGULAR_SDK_ROOT}")
set(_metax_triu_maca "${METAX_TRIANGULAR_SDK_ROOT}/lib/libmcruntime.so")
foreach(_input "${METAX_TRIANGULAR_SDK_ROOT}/include/mcr/mc_runtime.h"
    "${METAX_TRIANGULAR_SDK_ROOT}/include/mcr/mc_runtime_api_deprecated.h" "${_metax_triu_maca}")
  if(NOT EXISTS "${_input}" OR IS_DIRECTORY "${_input}")
    message(FATAL_ERROR "Select the native MACA SDK via METAX_TRIANGULAR_SDK_ROOT. Missing: ${_input}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_input}")
endforeach()

infiniops_add_provider_package(NAME metax_triangular ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${METAX_TRIANGULAR_SHARED_ROOT}" "${METAX_TRIANGULAR_SUBMISSION_ROOT}"
    "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES "${_metax_triu_maca}")
target_include_directories(infiniops_package_metax_triangular SYSTEM PRIVATE
  "${METAX_TRIANGULAR_SDK_ROOT}/include")
target_compile_options(infiniops_package_metax_triangular PRIVATE -x maca -std=c++17 -fvisibility=hidden)
