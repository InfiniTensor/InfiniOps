if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Native Hygon attention requires the DTK runtime")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_native_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func attention/attention_with_kv_cache
  SOURCES attention.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_native_attention)

option(INFINIOPS_HYGON_DECODE_PAGE16 "Enable experimental BF16 16-token paged decode" OFF)
if(INFINIOPS_HYGON_DECODE_PAGE16)
  include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
  target_link_libraries(infiniops_package_hygon_dtk_native_attention PRIVATE "${_hygon_dtk_hip_runtime}")
  target_compile_definitions(infiniops_package_hygon_dtk_native_attention PRIVATE INFINIOPS_HYGON_DECODE_PAGE16=1)
  set_property(TARGET infiniops_package_hygon_dtk_native_attention APPEND PROPERTY
    INFINIOPS_PRIVATE_HEADERS provider-package.cmake decode_page16.h)
endif()
