include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
find_library(_cnnl_extra NAMES cnnl_extra HINTS "$ENV{NEUWARE_HOME}/lib64" REQUIRED)
infiniops_add_provider_package(NAME cambricon_cnnl_flash_attn_with_kvcache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/attention_with_kv_cache
  SOURCES flash_attn_with_kvcache.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_cnnl}" "${_cnnl_extra}")
