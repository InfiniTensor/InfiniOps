if(INFINIOPS_TEST_OPS_SOURCE AND EXISTS "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/locked_native")
  add_test(NAME ascend_import_inputs COMMAND "${CMAKE_COMMAND}" -E env
    "INFINIOPS_TEST_OPS_SOURCE=${INFINIOPS_TEST_OPS_SOURCE}" "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/test_import_native.py")
endif()
