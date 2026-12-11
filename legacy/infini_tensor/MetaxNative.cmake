include("${CMAKE_CURRENT_LIST_DIR}/CudaNative.cmake")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "\nINFINIOPS_INTERNAL void register_infinitensor_metax_native(Registry &);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
  "\n    register_infinitensor_metax_native(*result);")

function(infiniops_attach_infinitensor_metax_native_bridge target)
  set(_legacy_providers "${PROJECT_SOURCE_DIR}/legacy/providers")
  set(_sources "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src")
  set(_maca_source "${_sources}/metax_native.cc")
  set(_mul_source "${_legacy_providers}/metax/mul.cc")
  set(_rope_stage "${PROJECT_BINARY_DIR}/generated/metax-f43-rope")
  infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_NATIVE_PINNED_OPS}"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cuda-native-rope.sha256" "${_rope_stage}"
    "fixed InfiniTensor MACA RoPE")
  get_target_property(_add_stage infiniops_package_metax_maca_add_v2
    INFINIOPS_METAX_PINNED_INCLUDE_DIR)
  get_target_property(_mul_stage infiniops_package_metax_maca_mul
    INFINIOPS_METAX_PINNED_INCLUDE_DIR)
  get_target_property(_rms_stage infiniops_package_metax_maca_rms_norm
    INFINIOPS_METAX_PINNED_INCLUDE_DIR)
  target_sources(${target} PRIVATE "${_maca_source}" "${_mul_source}")
  if(INFINIOPS_ENABLE_INFINITENSOR_METAX_ATEN)
    set_property(SOURCE "${_maca_source}" "${_mul_source}"
      APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_FIXED_METAX_NATIVE_ROUTES=1)
  endif()
  set_property(SOURCE "${_maca_source}" "${_mul_source}" PROPERTY
    COMPILE_OPTIONS -x maca -std=c++17)
  set_property(SOURCE "${_maca_source}" PROPERTY INCLUDE_DIRECTORIES
    "${_add_stage};${_rms_stage};${_rope_stage}")
  set_property(SOURCE "${_mul_source}" PROPERTY INCLUDE_DIRECTORIES "${_mul_stage}")
endfunction()
