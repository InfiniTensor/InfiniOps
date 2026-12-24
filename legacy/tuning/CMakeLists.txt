# Produce one private projection for every mapped overload in this build.
# A single definition across all translation units avoids divergent specializations.
if(NOT _legacy_projection_catalog OR NOT _selection_specs)
  return()
endif()
set(_catalog "${_legacy_projection_catalog}")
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
# Include registration objects added by a product after package discovery.
add_library(infiniops_projection_settings INTERFACE)
target_include_directories(infiniops_projection_settings INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}" ${_legacy_projection_adapters})
target_compile_definitions(infiniops_projection_settings INTERFACE
  INFINIOPS_PRIVATE_PROJECTIONS="generated_projections.h")
target_link_libraries(infiniops_build_settings INTERFACE infiniops_projection_settings)
target_link_libraries(infiniops PRIVATE infiniops_projection_settings)
install(FILES "${_report}" DESTINATION "${CMAKE_INSTALL_DATADIR}/InfiniOps")
