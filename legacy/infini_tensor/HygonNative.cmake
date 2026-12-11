list(APPEND _infinitensor_dispatch_operators Cat Convolution Gelu Relu Sigmoid Silu Softmax)
string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "\nINFINIOPS_INTERNAL void register_lm_native_cpu_cat_0(Registry &);"
  "\nINFINIOPS_INTERNAL void register_lm_native_cpu_relu_0(Registry &);"
  "\nINFINIOPS_INTERNAL void register_lm_native_cpu_silu_0(Registry &);"
  "\nINFINIOPS_INTERNAL void register_hygon_pilot_activations(Registry &);"
  "\nINFINIOPS_INTERNAL void register_hygon_pilot_convolution(Registry &);"
  "\nINFINIOPS_INTERNAL void register_hygon_pilot_softmax(Registry &);"
  "\nINFINIOPS_INTERNAL void register_infinitensor_hygon_native(Registry &);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
  "\n    register_lm_native_cpu_cat_0(*result);"
  "\n    register_lm_native_cpu_relu_0(*result);"
  "\n    register_lm_native_cpu_silu_0(*result);"
  "\n    register_hygon_pilot_activations(*result);"
  "\n    register_hygon_pilot_convolution(*result);"
  "\n    register_hygon_pilot_softmax(*result);"
  "\n    register_infinitensor_hygon_native(*result);")

function(infiniops_attach_infinitensor_hygon_native_bridge target)
  include("${PROJECT_SOURCE_DIR}/providers/hygon/dtk/Runtime.cmake")
  set(_legacy_providers "${PROJECT_SOURCE_DIR}/legacy/providers")
  target_sources(${target} PRIVATE
    "${_legacy_providers}/cpu/cat.cc"
    "${_legacy_providers}/cpu/relu.cc"
    "${_legacy_providers}/cpu/silu.cc")
  add_library(infiniops_infinitensor_hygon_native OBJECT
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/hygon_native.cc"
    "${_legacy_providers}/hygon/activations.cc"
    "${_legacy_providers}/hygon/convolution.cc"
    "${_legacy_providers}/hygon/softmax.cc")
  set_target_properties(infiniops_infinitensor_hygon_native PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(infiniops_infinitensor_hygon_native SYSTEM BEFORE PRIVATE
    "${_infinitensor_generated_compat}/include" "${PROJECT_SOURCE_DIR}/legacy/include")
  foreach(_package add_v2 gelu relu rms_norm sigmoid silu softmax)
    get_target_property(_stage "infiniops_package_hygon_dtk_${_package}" INFINIOPS_HYGON_PINNED_INCLUDE_DIR)
    target_include_directories(infiniops_infinitensor_hygon_native PRIVATE "${_stage}")
  endforeach()
  target_compile_definitions(infiniops_infinitensor_hygon_native PRIVATE WITH_HYGON=1)
  target_link_libraries(infiniops_infinitensor_hygon_native PRIVATE infiniops_build_settings)
  infiniops_hygon_dtk_device_code(infiniops_infinitensor_hygon_native)
  target_link_libraries(${target} PRIVATE infiniops_infinitensor_hygon_native)
endfunction()
