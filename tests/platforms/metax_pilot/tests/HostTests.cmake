if(EXISTS "${PROJECT_SOURCE_DIR}/providers/metax/extensions/pilot")
  add_test(NAME metax_pilot_inputs COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/test_incremental_source.py")
endif()
