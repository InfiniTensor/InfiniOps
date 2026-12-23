if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon KV write requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_KV_WRITE_PINNED_OPS)
  set(INFINIOPS_HYGON_KV_WRITE_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for DTK KV write")
endif()
set(_hygon_kv_write_native "${PROJECT_BINARY_DIR}/generated/hygon-kv-write-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_KV_WRITE_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_kv_write_native}" "KV write")

infiniops_add_provider_package(NAME hygon_dtk_reshape_and_cache_flash ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS attention/reshape_and_cache_flash
  SOURCES reshape_and_cache_flash.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_kv_write_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_reshape_and_cache_flash)
target_compile_definitions(infiniops_package_hygon_dtk_reshape_and_cache_flash PRIVATE WITH_HYGON=1)
