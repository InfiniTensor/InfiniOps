# Produce one private projection for every mapped overload in this build.
# A single definition across all translation units avoids divergent specializations.
if(NOT INFINIOPS_ENABLE_LM_COMPAT OR NOT _selection_specs)
  return()
endif()
set(_catalog "${INFINIOPS_LM_COMPAT_INCLUDE}/compat-catalog.json")
if(NOT EXISTS "${_catalog}")
  message(FATAL_ERROR "Missing compatibility catalog for the selected profile")
endif()
set(_tool "${CMAKE_CURRENT_SOURCE_DIR}/project.py")
set(_views "${CMAKE_CURRENT_BINARY_DIR}/generated_projections.h")
set(_report "${CMAKE_CURRENT_BINARY_DIR}/projections.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_tool}" ${_selection_specs})
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_tool}"
  "${_catalog}" "${_views}" ${_selection_specs} --report "${_report}"
  COMMAND_ERROR_IS_FATAL ANY)
foreach(_target IN ITEMS infiniops ${_provider_package_targets})
  target_include_directories(${_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_SOURCE_DIR}/legacy/lm/adapters")
  target_compile_definitions(${_target} PRIVATE
    INFINIOPS_PRIVATE_PROJECTIONS="generated_projections.h")
endforeach()
install(FILES "${_report}" DESTINATION "${CMAKE_INSTALL_DATADIR}/InfiniOps")
