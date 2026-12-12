set(_infinitensor_ascend_slots "${CMAKE_CURRENT_LIST_DIR}/ascend-aten-slots.json")
list(APPEND _infinitensor_slot_arguments --fixed-device-slots Ascend "${_infinitensor_ascend_slots}")
list(APPEND _infinitensor_slot_manifests "${_infinitensor_ascend_slots}")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "\nINFINIOPS_INTERNAL void register_infinitensor_ascend_aten(Registry &);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
  "\n    register_infinitensor_ascend_aten(*result);")

set(_infinitensor_ascend_native_operators add cat matmul mul rms_norm)
foreach(_operation IN LISTS _infinitensor_ascend_native_operators)
  string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
    "\nINFINIOPS_INTERNAL void register_infinitensor_ascend_${_operation}(Registry &);")
  string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
    "\n    register_infinitensor_ascend_${_operation}(*result);")
endforeach()

function(infiniops_attach_infinitensor_ascend_bridge target)
  target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/ascend_aten.cc")
  include("${PROJECT_SOURCE_DIR}/providers/ascend/common/Cann82.cmake")
  infiniops_verify_cann82_opapi("${INFINIOPS_ASCEND_TORCH_CANN}")
  foreach(_operation IN LISTS _infinitensor_ascend_native_operators)
    set(_source "${PROJECT_SOURCE_DIR}/legacy/providers/ascend/f43/${_operation}.cc")
    target_sources(${target} PRIVATE "${_source}")
    set_property(SOURCE "${_source}" APPEND PROPERTY INCLUDE_DIRECTORIES
      "${INFINIOPS_ASCEND_TORCH_CANN}/include")
  endforeach()
  target_link_libraries(${target} PRIVATE
    "${INFINIOPS_ASCEND_TORCH_CANN}/lib64/libopapi.so"
    "${INFINIOPS_ASCEND_TORCH_CANN}/lib64/libascendcl.so"
    ${CMAKE_DL_LIBS})
endfunction()
