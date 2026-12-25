file(GLOB _recipes CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/generators/*.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_recipes})
_infiniops_write_generator_response("${_generated}/suites.rsp"
  --contracts ${_contract_files} --suites ${_suite_files}
  --output "${_generated}/shared_suites.cc"
  --suite-output-dir "${_generated}/suites"
  --tensor-output-dir "${_generated}/tensor_cases"
  --chunk-dir "${_generated}/suite_sources"
  --nvidia-count-output "${_generated}/nvidia_suite_case_count.txt")
execute_process(COMMAND "${Python3_EXECUTABLE}" -X utf8
  "${PROJECT_SOURCE_DIR}/tools/generate_suites.py"
  "@${_generated}/suites.rsp"
  RESULT_VARIABLE _suite_result)
if(NOT _suite_result STREQUAL "0")
  message(FATAL_ERROR "Every public contract needs a valid nonempty shared suite: ${_suite_result}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/tools/generate_suites.py"
  "${PROJECT_SOURCE_DIR}/tools/runner_codegen.py")
