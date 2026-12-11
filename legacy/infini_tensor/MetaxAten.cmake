include("${CMAKE_CURRENT_LIST_DIR}/CudaCopy.cmake")
set(_infinitensor_metax_slots "${CMAKE_CURRENT_LIST_DIR}/metax-aten-slots.json")
list(APPEND _infinitensor_slot_arguments --fixed-device-slots Metax "${_infinitensor_metax_slots}")
list(APPEND _infinitensor_slot_manifests "${_infinitensor_metax_slots}")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "\nINFINIOPS_INTERNAL void register_infinitensor_metax_aten(Registry &);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
  "\n    register_infinitensor_metax_aten(*result);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "\nINFINIOPS_INTERNAL void register_infinitensor_metax_activations(Registry &);"
  "\nINFINIOPS_INTERNAL void register_infinitensor_metax_copy(Registry &);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
  "\n    register_infinitensor_metax_activations(*result);"
  "\n    register_infinitensor_metax_copy(*result);")

function(infiniops_attach_infinitensor_metax_aten_bridge target)
  target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/metax_aten.cc")
  set(_relu_stage "${PROJECT_BINARY_DIR}/generated/metax-f43-relu-support")
  infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_ACTIVATIONS_PINNED_OPS}"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/metax-relu-support.sha256" "${_relu_stage}"
    "fixed InfiniTensor MACA ReLU support")
  get_target_property(_activation_stage infiniops_package_metax_maca_activations
    INFINIOPS_METAX_PINNED_INCLUDE_DIR)
  get_target_property(_silu_stage infiniops_package_metax_maca_silu
    INFINIOPS_METAX_PINNED_INCLUDE_DIR)
  get_target_property(_softmax_stage infiniops_package_metax_maca_softmax
    INFINIOPS_METAX_PINNED_INCLUDE_DIR)
  set(_activation_source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/metax_activations.cc")
  target_sources(${target} PRIVATE "${_activation_source}")
  set_property(SOURCE "${_activation_source}" PROPERTY COMPILE_OPTIONS -x maca -std=c++17)
  set_property(SOURCE "${_activation_source}" PROPERTY INCLUDE_DIRECTORIES
    "${_activation_stage};${_relu_stage};${_silu_stage};${_softmax_stage}")
  set(_copy_stage "${PROJECT_BINARY_DIR}/generated/metax-f43-copy")
  infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_NATIVE_PINNED_OPS}"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cuda-copy-kernel.sha256" "${_copy_stage}"
    "fixed InfiniTensor MACA Copy")
  set(_copy_source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/metax_copy.cc")
  set(_copy_wrapper "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-f43ba8c/src/native/cuda/ops/copy/kernel.h")
  file(SHA256 "${_copy_wrapper}" _copy_wrapper_hash)
  if(NOT _copy_wrapper_hash STREQUAL "bb9c839ce156ae011a19452637a7318cdbeb43d60003443ec68378765eafc77d")
    message(FATAL_ERROR "Fixed InfiniTensor Copy wrapper hash mismatch")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_copy_wrapper}")
  target_sources(${target} PRIVATE "${_copy_source}")
  set_property(SOURCE "${_copy_source}" PROPERTY COMPILE_OPTIONS -x maca -std=c++17)
  set_property(SOURCE "${_copy_source}" PROPERTY INCLUDE_DIRECTORIES
    "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-f43ba8c/src;${_copy_stage}")
endfunction()
