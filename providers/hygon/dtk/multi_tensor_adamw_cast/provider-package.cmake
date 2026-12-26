if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon multi-tensor AdamW requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_multi_tensor_adamw_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS optimizer/multi_tensor_adamw_cast
  SOURCES multi_tensor_adamw_cast.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_multi_tensor_adamw_cast)
option(INFINIOPS_HYGON_ADAMW_WIDE_BATCH "Allow up to 64 shards per DTK AdamW launch" OFF)
if(INFINIOPS_HYGON_ADAMW_WIDE_BATCH)
  target_compile_definitions(infiniops_package_hygon_dtk_multi_tensor_adamw_cast PRIVATE
    INFINIOPS_HYGON_ADAMW_WIDE_BATCH=1)
  # Distinguish binaries with the extra specialization in the provider lock.
  set_property(TARGET infiniops_package_hygon_dtk_multi_tensor_adamw_cast APPEND PROPERTY
    INFINIOPS_PRIVATE_HEADERS provider-package.cmake)
endif()
