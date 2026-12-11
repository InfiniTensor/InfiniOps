set(INFINIOPS_PREVIOUS_CONTRACT_CATALOG "" CACHE PATH
  "Installed contract catalog of an earlier compatible release of this profile")
set(_previous_catalog_args)
if(INFINIOPS_PREVIOUS_CONTRACT_CATALOG)
  file(GLOB _previous_catalog_inputs CONFIGURE_DEPENDS
    "${INFINIOPS_PREVIOUS_CONTRACT_CATALOG}/*.contract.json")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_previous_catalog_inputs})
  list(APPEND _previous_catalog_args
    --previous-catalog "${INFINIOPS_PREVIOUS_CONTRACT_CATALOG}")
endif()
_infiniops_write_generator_response("${_generated}/contracts.rsp"
  --contract ${_contract_files} --output "${_generated}/include/infini/ops/contracts"
  --catalog-source "${_generated}/catalog.cc" --defaults ${_default_files}
  ${_previous_catalog_args})
execute_process(COMMAND "${Python3_EXECUTABLE}" -X utf8
  "${PROJECT_SOURCE_DIR}/tools/generate_contracts.py"
  "@${_generated}/contracts.rsp"
  RESULT_VARIABLE _generation_result)
if(NOT _generation_result STREQUAL "0")
  message(FATAL_ERROR "Public contract generation failed: ${_generation_result}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/tools/generate_contracts.py"
  "${PROJECT_SOURCE_DIR}/tools/device_catalog.py"
  "${PROJECT_SOURCE_DIR}/tools/device_catalog.json")
