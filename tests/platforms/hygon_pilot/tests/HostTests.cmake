if(EXISTS "${PROJECT_SOURCE_DIR}/legacy/providers/hygon")
  add_test(NAME hygon_pilot_inputs COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/test_prepare_source.py")
endif()
