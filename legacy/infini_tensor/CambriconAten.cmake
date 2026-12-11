include("${CMAKE_CURRENT_LIST_DIR}/CudaCopy.cmake")
set(_infinitensor_cambricon_slots "${CMAKE_CURRENT_LIST_DIR}/cambricon-aten-slots.json")
list(APPEND _infinitensor_slot_arguments --fixed-device-slots Cambricon "${_infinitensor_cambricon_slots}")
list(APPEND _infinitensor_slot_manifests "${_infinitensor_cambricon_slots}")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "\nINFINIOPS_INTERNAL void register_infinitensor_cambricon_aten(Registry &);"
  "\nINFINIOPS_INTERNAL void register_infinitensor_cambricon_add(Registry &);"
  "\nINFINIOPS_INTERNAL void register_infinitensor_cambricon_copy(Registry &);"
  "\nINFINIOPS_INTERNAL void register_infinitensor_cambricon_rms_norm(Registry &);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
  "\n    register_infinitensor_cambricon_aten(*result);"
  "\n    register_infinitensor_cambricon_add(*result);"
  "\n    register_infinitensor_cambricon_copy(*result);"
  "\n    register_infinitensor_cambricon_rms_norm(*result);")

function(infiniops_attach_infinitensor_cambricon_bridge target)
  target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/cambricon_aten.cc")
  set(_bang_bridge "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/cambricon_bang_f43.cc")
  include("${PROJECT_SOURCE_DIR}/providers/cambricon/bang/add/FrozenF43.cmake")
  infiniops_attach_cambricon_f43_add(${target} "${_bang_bridge}")
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CambriconNative.cmake")
  infiniops_attach_infinitensor_cambricon_native(${target} "${_bang_bridge}")
endfunction()
