include_guard(GLOBAL)

if(TARGET InfiniOps::infiniops AND NOT TARGET infiniops_build_settings)
  set(_metax_mrope_compat "${InfiniOps_ENABLE_LM_COMPAT}")
else()
  set(_metax_mrope_compat "${INFINIOPS_ENABLE_LM_COMPAT}")
endif()
if(NOT _metax_mrope_compat OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The MetaX MRoPE extension requires the Linux LM compatibility SDK")
endif()

set(_metax_mrope_modern "${CMAKE_CURRENT_LIST_DIR}/../../../../providers/metax/maca/mrope")
if(NOT TARGET infiniops_package_metax_maca_mrope)
  include("${_metax_mrope_modern}/provider-package.cmake")
endif()
target_compile_definitions(infiniops_package_metax_maca_mrope PRIVATE INFINIOPS_METAX_MROPE_LEGACY_DEFAULT=1)
infiniops_add_provider_package(NAME metax_mrope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES mrope.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_mrope_modern}" "${PROJECT_BINARY_DIR}/generated/compat/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_mrope PRIVATE -x maca -std=c++17 -fvisibility=hidden)
