if(EXISTS "${PROJECT_SOURCE_DIR}/legacy/providers/metax/extensions/pilot" AND
   EXISTS "${PROJECT_SOURCE_DIR}/legacy/cmake/MetaxPilot.cmake")
  add_test(NAME metax_pilot_inputs COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/test_incremental_source.py")
endif()
