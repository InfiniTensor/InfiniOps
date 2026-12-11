include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")

function(infiniops_attach_metax_stock_aten product)
  infiniops_metax_linked_torch_libraries(_torch_libraries)
  set(_runtime "${METAX_LINKED_BRIDGE_ROOT}/lib/libruntime_cu.so")
  if(NOT EXISTS "${_runtime}")
    message(FATAL_ERROR "The fixed MetaX ATen recipe requires the Cu-Bridge runtime at ${_runtime}")
  endif()
  set(_submission "${PROJECT_SOURCE_DIR}/providers/common/aten/cuda_style/submission.cc")
  add_library(infiniops_metax_stock_aten OBJECT "${_submission}")
  set_target_properties(infiniops_metax_stock_aten PROPERTIES
    POSITION_INDEPENDENT_CODE ON INFINIOPS_PROVIDER_SOURCES "${_submission}")
  target_link_libraries(infiniops_metax_stock_aten PRIVATE infiniops_build_settings)
  infiniops_configure_metax_linked_torch(infiniops_metax_stock_aten)
  target_link_libraries(${product} PRIVATE infiniops_metax_stock_aten
    "-Wl,--no-as-needed" ${_torch_libraries} "${_runtime}" "-Wl,--as-needed")
endfunction()
