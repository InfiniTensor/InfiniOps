include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")

function(infiniops_attach_ascend_stock_aten product)
  if(NOT INFINIOPS_LIBSTDCXX_ABI EQUAL 1)
    message(FATAL_ERROR "The fixed InfiniTensor Ascend ATen recipe requires the libstdc++ ABI 1")
  endif()
  infiniops_ascend_torch_npu_runtime()
  target_sources(infiniops_ascend_torch_npu_runtime PRIVATE
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/submission.cc"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/binary.cc"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tensor_ops.cc")
  target_link_libraries(infiniops_ascend_torch_npu_runtime PRIVATE infiniops_build_settings)
  target_link_libraries(${product} PRIVATE infiniops_ascend_torch_npu_runtime)
endfunction()
