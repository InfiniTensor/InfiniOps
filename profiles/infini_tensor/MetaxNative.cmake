list(APPEND _profile_platform_packages
  cpu/native/add_v2 cpu/native/mul cpu/native/rms_norm)
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/NativeCpu.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/MetaxNativeProviders.cmake")

function(infiniops_attach_infinitensor_profile target)
  infiniops_attach_infinitensor_native_cpu_bridge(${target})
  infiniops_attach_infinitensor_metax_native_bridge(${target})
endfunction()
