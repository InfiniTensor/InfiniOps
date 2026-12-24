set(_infinitensor_legacy_root "${CMAKE_CURRENT_LIST_DIR}")
set(_infinitensor_generated_compat "${PROJECT_BINARY_DIR}/generated/infinitensor-compat")
function(infiniops_prepare_infinitensor_legacy)
  if(_typed_facades OR _selection_specs)
    set(_typed_catalog --contract-catalog ${_contract_files})
  endif()
  set(_legacy "${PROJECT_SOURCE_DIR}/legacy")
  set(_frozen "${_legacy}/frozen/infiniops-f43ba8c")
  set(_include "${_infinitensor_generated_compat}/include")
  if(_selection_specs)
    # Reuse only matching declarations. The native registrations and slots
    # belong to this profile, not to the catalog supplying the projections.
    if(_compatibility_maps)
      set(_projections --projection-map ${_compatibility_maps})
      set(_legacy_projection_catalog "${_include}/compat-catalog.json" PARENT_SCOPE)
      set(_profile_tuning_inputs ${_infinitensor_slot_manifests} PARENT_SCOPE)
    endif()
  endif()
  set(_inventory "${_infinitensor_legacy_root}/legacy-inventory.json")
  set(_shared_inventory "${_infinitensor_legacy_root}/shared-inventory.json")
  set(_dispatch_profile "${_infinitensor_legacy_root}/legacy-dispatch.json")
  set(_shared_dispatch_profile "${_infinitensor_legacy_root}/shared-dispatch.json")
  set(_overrides "${_frozen}/shared-replacements")
  set(_response "${_infinitensor_generated_compat}/compat.rsp")
  _infiniops_write_generator_response("${_response}"
    --source "${_legacy}/frozen/infiniops-1ca4777" --additional-source "${_frozen}"
    --declaration-overrides "${_overrides}"
    --inventory "${_inventory}" --inventory "${_shared_inventory}" ${_infinitensor_extra_inventory_arguments}
    --output "${_include}" ${_infinitensor_slot_arguments} ${_typed_facades} ${_typed_catalog} ${_projections})
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_legacy}/tools/generate_compat.py"
    "@${_response}" RESULT_VARIABLE _result)
  if(NOT _result STREQUAL "0")
    message(FATAL_ERROR "Fixed InfiniTensor compatibility generation failed: ${_result}")
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_legacy}/tools/generate_dispatch_compat.py"
    --catalog "${_include}/compat-catalog.json"
    --profile "${_dispatch_profile}" --profile "${_shared_dispatch_profile}"
    ${_infinitensor_extra_dispatch_arguments}
    --header "${_include}/infini/ops/compat/generated_dispatch.h"
    --source "${_infinitensor_generated_compat}/src/legacy_dispatch.cc"
    --operators ${_infinitensor_dispatch_operators}
    RESULT_VARIABLE _result)
  if(NOT _result STREQUAL "0")
    message(FATAL_ERROR "Fixed InfiniTensor dispatch generation failed: ${_result}")
  endif()
  file(GLOB_RECURSE _headers CONFIGURE_DEPENDS
    "${_legacy}/frozen/infiniops-1ca4777/src/*.h" "${_frozen}/src/*.h"
    "${_overrides}/src/*.h")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${_headers} ${_compatibility_maps} "${_frozen}/public-inputs.json" "${_overrides}/public-inputs.json"
    ${_infinitensor_slot_manifests} ${_infinitensor_extra_dispatch_inputs} ${_infinitensor_extra_inventory_inputs}
    "${_inventory}" "${_dispatch_profile}" "${_shared_inventory}" "${_shared_dispatch_profile}"
    "${_legacy}/tools/generate_compat.py" "${_legacy}/tools/generate_dispatch_compat.py"
    "${_legacy}/tools/cache_schema.json")
endfunction()

function(infiniops_attach_infinitensor_generated_bridge target)
  include("${_infinitensor_generated_compat}/sources.cmake")
  target_sources(${target} PRIVATE ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES}
    "${_infinitensor_generated_compat}/src/legacy_dispatch.cc")
  target_include_directories(${target} SYSTEM BEFORE PUBLIC
    $<BUILD_INTERFACE:${_infinitensor_generated_compat}/include>)
  infiniops_install_headers("${_infinitensor_generated_compat}/include")
endfunction()
