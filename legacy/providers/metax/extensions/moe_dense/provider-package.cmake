if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_moe_dense_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_moe_dense_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_moe_dense_compat)
  message(FATAL_ERROR "The MetaX expert compute extension needs the LM compatibility SDK")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
set(_metax_moe_dense_runtime "${METAX_LINKED_SDK_ROOT}/lib/libmcruntime.so")
set(_metax_moe_dense_blas "${METAX_LINKED_SDK_ROOT}/lib/libmcblas.so")
foreach(_input "${_metax_moe_dense_runtime}" "${_metax_moe_dense_blas}")
  if(NOT EXISTS "${_input}")
    message(FATAL_ERROR "MetaX expert compute input missing: ${_input}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_input}")
endforeach()

infiniops_add_provider_package(NAME metax_moe_dense ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../../../providers/metax/maca/common/blas_handle.h providers/dense_device.h
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/common" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES "${_metax_moe_dense_runtime}" "${_metax_moe_dense_blas}")
target_include_directories(infiniops_package_metax_moe_dense SYSTEM PRIVATE "${METAX_LINKED_SDK_ROOT}/include")
target_compile_options(infiniops_package_metax_moe_dense PRIVATE -x maca -std=c++17 -fvisibility=hidden)
