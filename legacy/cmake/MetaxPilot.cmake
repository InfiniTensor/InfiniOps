set(_profile_metax_pilot_adapters
  "${CMAKE_CURRENT_LIST_DIR}/../providers/metax/add.cc"
  "${CMAKE_CURRENT_LIST_DIR}/../providers/metax/copy.cc"
  "${CMAKE_CURRENT_LIST_DIR}/../providers/metax/fill.cc"
  "${CMAKE_CURRENT_LIST_DIR}/../providers/metax/rms_norm.cc"
  "${CMAKE_CURRENT_LIST_DIR}/../providers/metax/silu_and_mul.cc")

function(infiniops_attach_pilot_sampling)
  option(METAX_LEGACY_HOST_SAMPLING "Enable the fixed MetaX SDK's CPU sampling route" OFF)
  if(METAX_LEGACY_HOST_SAMPLING)
    include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../providers/cpu/sampling/provider.cmake")
    infiniops_add_pinned_cpu_sampling("${PILOT_OLD_SOURCE}" "${PILOT_STACK_LOCK}")
  endif()
endfunction()
