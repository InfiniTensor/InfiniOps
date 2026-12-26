include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
find_library(_cnnl_extra NAMES cnnl_extra HINTS "$ENV{NEUWARE_HOME}/lib64" REQUIRED)
option(INFINIOPS_CAMBRICON_KV_PAGE32 "Enable BF16 PHBD 32-token CNNL decode" OFF)
set(_kv_headers ../common/runtime.h ../common/Runtime.cmake)
set(_kv_libs)
if(INFINIOPS_CAMBRICON_KV_PAGE32)
  file(SHA256 "${_headers}/cnnl_extra.h" _kv_extra_sha)
  if(NOT _kv_extra_sha STREQUAL "873c8c85892ce411c1c2c4c6d437074fe9cbe190b127e5e2740db3e4b93c09a6")
    message(FATAL_ERROR "CNNL page32 requires the qualified cnnl_extra.h for v9")
  endif()
  include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
  infiniops_cambricon_bang_toolchain(_cncc _arch)
  set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-kv-page32.o")
  infiniops_compile_bang_object("${_obj}" "${_cncc}"
    FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
          "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/page32.mlu"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/page32.mlu" "${CMAKE_CURRENT_LIST_DIR}/page32.h")
  set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(infiniops_cambricon_page32 STATIC "${_obj}")
  set_target_properties(infiniops_cambricon_page32 PROPERTIES LINKER_LANGUAGE CXX)
  list(APPEND _kv_libs infiniops_cambricon_page32)
  list(APPEND _kv_headers page32.h page32.mlu ../common/workspace.h ../../bang/common/Toolchain.cmake)
endif()
infiniops_add_provider_package(NAME cambricon_cnnl_flash_attn_with_kvcache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/attention_with_kv_cache
  PRIVATE_HEADERS ${_kv_headers}
  SOURCES flash_attn_with_kvcache.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  LINK_LIBRARIES ${_kv_libs} InfiniRT::BackendRuntime "${_cnnl}" "${_cnnl_extra}")
if(INFINIOPS_CAMBRICON_KV_PAGE32)
  target_compile_definitions(infiniops_package_cambricon_cnnl_flash_attn_with_kvcache PRIVATE
    INFINIOPS_CAMBRICON_KV_PAGE32=1)
endif()
