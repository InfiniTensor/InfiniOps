include_guard(GLOBAL)

if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_resize_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_resize_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_resize_compat)
  message(FATAL_ERROR "The MetaX resize extension needs the LM compatibility SDK")
endif()
set(_metax_resize_modern "${CMAKE_CURRENT_LIST_DIR}/../../../../providers/metax/maca/resize_bilinear2d")
if(NOT TARGET infiniops_package_metax_maca_resize_bilinear2d)
  include("${_metax_resize_modern}/provider-package.cmake")
endif()
target_compile_definitions(infiniops_package_metax_maca_resize_bilinear2d PRIVATE INFINIOPS_METAX_RESIZE_LEGACY_DEFAULT=1)
infiniops_add_provider_package(NAME metax_resize ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES resize_bilinear2d.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_resize_modern}" "${METAX_RESIZE_SHARED_ROOT}" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_resize PRIVATE -x maca -std=c++17 -fvisibility=hidden)
