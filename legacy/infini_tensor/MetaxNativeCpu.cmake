# The native-only profile preserves the fixed consumer's weak references to
# unused ATen entry points.
set(_infinitensor_dispatch_operators Add Mul RmsNorm)
set(INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "INFINIOPS_INTERNAL void register_lm_native_cpu_add_0(Registry &);
INFINIOPS_INTERNAL void register_infinitensor_cpu_native_mul(Registry &);
INFINIOPS_INTERNAL void register_lm_native_cpu_rms_norm_0(Registry &);")
set(INFINIOPS_PROFILE_REGISTRATION_CALL
  "    register_lm_native_cpu_add_0(*result);
    register_infinitensor_cpu_native_mul(*result);
    register_lm_native_cpu_rms_norm_0(*result);")

function(infiniops_attach_infinitensor_metax_native_cpu_bridge target)
  set(_native "${PROJECT_SOURCE_DIR}/legacy/providers/cpu")
  target_sources(${target} PRIVATE
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/cpu_native_mul.cc"
    "${_native}/add.cc" "${_native}/rms_norm.cc")
  target_compile_definitions(${target} PRIVATE WITH_CPU=1)
endfunction()
