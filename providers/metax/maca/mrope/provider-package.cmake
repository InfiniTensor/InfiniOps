if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX MRoPE requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX MRoPE requires an explicitly selected mxcc CXX toolchain")
endif()
if(METAX_LINKED_SDK_ROOT)
  include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
  infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
endif()

set(METAX_MROPE_SHARED_ROOT "" CACHE PATH "Override the pinned shared MRoPE source root")
set(METAX_MROPE_CAST_ROOT "" CACHE PATH "Override the pinned MetaX native caster source root")
if((NOT METAX_MROPE_SHARED_ROOT OR NOT METAX_MROPE_CAST_ROOT) AND NOT PILOT_OLD_SOURCE)
  message(FATAL_ERROR "MetaX MRoPE requires PILOT_OLD_SOURCE or both pinned source root overrides")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")

set(_metax_mrope_shared "${METAX_MROPE_SHARED_ROOT}")
if(NOT _metax_mrope_shared)
  set(_metax_mrope_shared "${PILOT_OLD_SOURCE}/src")
endif()
set(_metax_mrope_cast "${METAX_MROPE_CAST_ROOT}")
if(NOT _metax_mrope_cast)
  set(_metax_mrope_cast "${PILOT_OLD_SOURCE}/src")
endif()
get_filename_component(_metax_mrope_shared "${_metax_mrope_shared}" ABSOLUTE)
get_filename_component(_metax_mrope_cast "${_metax_mrope_cast}" ABSOLUTE)

set(_metax_mrope_staged "${PROJECT_BINARY_DIR}/generated/metax-mrope")
infiniops_stage_cuda_style_source_directory("${_metax_mrope_shared}"
  "${CMAKE_CURRENT_LIST_DIR}/shared-source.sha256" "${_metax_mrope_staged}" "MRoPE")
infiniops_stage_cuda_style_source_directory("${_metax_mrope_cast}"
  "${CMAKE_CURRENT_LIST_DIR}/maca-source.sha256" "${_metax_mrope_staged}" "MACA MRoPE")

infiniops_add_provider_package(NAME metax_maca_mrope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS position/mrope SOURCES mrope.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_mrope_staged}" LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_mrope PRIVATE -x maca -std=c++17 -fvisibility=hidden)
