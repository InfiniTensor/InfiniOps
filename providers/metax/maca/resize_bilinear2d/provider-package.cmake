if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX bilinear resize requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX bilinear resize requires an explicitly selected mxcc CXX toolchain")
endif()
if(METAX_LINKED_SDK_ROOT)
  include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
  infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
endif()

set(METAX_RESIZE_SHARED_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/resize_bilinear2d"
  CACHE PATH "Private device implementation for bilinear resize")
if(NOT EXISTS "${METAX_RESIZE_SHARED_ROOT}/device_kernel.cuh")
  message(FATAL_ERROR "Missing the private bilinear device header: ${METAX_RESIZE_SHARED_ROOT}")
endif()
infiniops_add_provider_package(NAME metax_maca_resize_bilinear2d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/resize_bilinear2d SOURCES resize_bilinear2d.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${METAX_RESIZE_SHARED_ROOT}" LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_resize_bilinear2d PRIVATE -x maca -std=c++17 -fvisibility=hidden)
