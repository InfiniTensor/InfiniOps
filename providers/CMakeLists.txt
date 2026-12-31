_infiniops_implementation_args(_leaves "${_generated}/contract-index.json" ${_provider_package_targets})
get_property(_generated_sources GLOBAL PROPERTY INFINIOPS_GENERATED_PROVIDER_SOURCES)
foreach(_source IN LISTS _generated_sources)
  list(APPEND _leaves --generated "${_source}")
endforeach()
_infiniops_write_generator_response("${_generated}/providers.rsp"
  --output "${_generated}/provider_assembly.cc"
  --count-output "${_generated}/provider_count.txt" ${_leaves} ${_provider_sources})
execute_process(COMMAND "${Python3_EXECUTABLE}" -X utf8
  "${PROJECT_SOURCE_DIR}/tools/assemble_providers.py"
  "@${_generated}/providers.rsp"
  RESULT_VARIABLE _assembly_result)
if(NOT _assembly_result STREQUAL "0")
  message(FATAL_ERROR "Provider assembly failed: ${_assembly_result}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/tools/assemble_providers.py")
configure_file(ProductRegistry.cc.in "${_generated}/product_registry.cc" @ONLY)
if(_plain_provider_sources)
  add_library(infiniops_builtin_providers OBJECT ${_plain_provider_sources})
  target_link_libraries(infiniops_builtin_providers PRIVATE infiniops_build_settings)
  set_target_properties(infiniops_builtin_providers PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(NOT MSVC)
    target_compile_options(infiniops_builtin_providers PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
  endif()
endif()
