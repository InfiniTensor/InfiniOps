include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_ascend_torch_npu_runtime()
infiniops_add_provider_package(NAME ascend_torch_npu_max_pool2d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/max_pool2d LANGUAGES CXX SOURCES max_pool2d.cc
  LINK_LIBRARIES infiniops_ascend_torch_npu_runtime)
if(INFINIOPS_ENABLE_INFINITENSOR_ASCEND_ATEN_HOOKS)
  target_compile_definitions(infiniops_package_ascend_torch_npu_max_pool2d PRIVATE
    INFINIOPS_ASCEND_TORCH_NPU_LEGACY_POOLING=1)
endif()
