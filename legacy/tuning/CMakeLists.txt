# Keep only the compatibility projection here.
if(_legacy_tuning_sources)
  set_property(SOURCE ${_legacy_tuning_sources} TARGET_DIRECTORY infiniops
    APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}")
  set_property(SOURCE ${_legacy_tuning_sources} TARGET_DIRECTORY infiniops
    APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_LEGACY_TUNING=1)
endif()
foreach(_target IN LISTS _provider_package_targets)
  get_property(_contracts TARGET ${_target} PROPERTY INFINIOPS_LEGACY_TUNING_CONTRACTS)
  if(_contracts)
    target_include_directories(${_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
    set(_specs "")
    foreach(_contract IN LISTS _contracts)
      list(APPEND _specs "${PROJECT_SOURCE_DIR}/contracts/${_contract}.json")
    endforeach()
    set(_views "${_target}_views.h")
    set(_projection_tool "${CMAKE_CURRENT_SOURCE_DIR}/project.py")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_projection_tool}" ${_specs})
    execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_projection_tool}"
      "${_generated}/compat/include/compat-catalog.json"
      "${CMAKE_CURRENT_BINARY_DIR}/${_views}" ${_specs} COMMAND_ERROR_IS_FATAL ANY)
    target_compile_definitions(${_target} PRIVATE INFINIOPS_PRIVATE_PROJECTIONS="${_views}")
  endif()
endforeach()
