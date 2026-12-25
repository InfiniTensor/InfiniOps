if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_resize_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_resize_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_resize_compat)
  message(FATAL_ERROR "The MetaX resize extension needs the LM compatibility SDK")
endif()

set(METAX_RESIZE_SHARED_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/common/cuda_style/resize_bilinear2d"
  CACHE PATH "Private device implementation for bilinear resize")
if(NOT EXISTS "${METAX_RESIZE_SHARED_ROOT}/device_kernel.cuh")
  message(FATAL_ERROR "Missing the private bilinear device header: ${METAX_RESIZE_SHARED_ROOT}")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../../../providers/metax/maca/VerifySDK.cmake")
infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
set(_metax_resize_runtime "${METAX_LINKED_SDK_ROOT}/lib/libmcruntime.so")
if(NOT EXISTS "${_metax_resize_runtime}")
  message(FATAL_ERROR "Select the MACA SDK via METAX_LINKED_SDK_ROOT")
endif()
infiniops_add_provider_package(NAME metax_resize ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${METAX_RESIZE_SHARED_ROOT}" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES "${_metax_resize_runtime}")
target_include_directories(infiniops_package_metax_resize SYSTEM PRIVATE "${METAX_LINKED_SDK_ROOT}/include")
target_compile_options(infiniops_package_metax_resize PRIVATE -x maca -std=c++17 -fvisibility=hidden)
