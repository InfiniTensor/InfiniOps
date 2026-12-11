include_guard(GLOBAL)
include(CheckCXXSourceCompiles)

# Probe the effective target compiler and flags. Never run target executables,
# infer an ABI from the OS, or reuse a result after flags change on reconfigure.
function(infiniops_configure_abi include_root)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  if(TARGET InfiniRT::infinirt)
    list(APPEND CMAKE_REQUIRED_LIBRARIES InfiniRT::infinirt)
    set(_abi_runtime_link LINK_LIBRARIES InfiniRT::infinirt)
  endif()
  if(CMAKE_BUILD_TYPE)
    set(CMAKE_TRY_COMPILE_CONFIGURATION "${CMAKE_BUILD_TYPE}")
  endif()
  foreach(_probe IN ITEMS INFINIOPS_HAS_CXX_STDLIB INFINIOPS_USES_LIBSTDCXX
      INFINIOPS_LIBSTDCXX_ABI_ZERO INFINIOPS_LIBSTDCXX_ABI_ONE)
    unset(${_probe} CACHE)
  endforeach()
  check_cxx_source_compiles("#include <string>\nint main() { std::string value; return value.size(); }"
    INFINIOPS_HAS_CXX_STDLIB)
  if(NOT INFINIOPS_HAS_CXX_STDLIB)
    message(FATAL_ERROR "Cannot compile the configured C++ standard library")
  endif()
  check_cxx_source_compiles("#include <string>\n#ifndef __GLIBCXX__\n#error not libstdc++\n#endif\nint main() { return 0; }"
    INFINIOPS_USES_LIBSTDCXX)
  set(INFINIOPS_CXX_STDLIB "other")
  set(INFINIOPS_LIBSTDCXX_ABI -1)
  if(INFINIOPS_USES_LIBSTDCXX)
    set(INFINIOPS_CXX_STDLIB "libstdc++")
    foreach(_value IN ITEMS 0 1)
      if(_value EQUAL 0)
        set(_probe INFINIOPS_LIBSTDCXX_ABI_ZERO)
      else()
        set(_probe INFINIOPS_LIBSTDCXX_ABI_ONE)
      endif()
      check_cxx_source_compiles("#include <string>\n#if !defined(_GLIBCXX_USE_CXX11_ABI) || _GLIBCXX_USE_CXX11_ABI != ${_value}\n#error different libstdc++ ABI\n#endif\nint main() { return 0; }" ${_probe})
      if(${_probe})
        set(INFINIOPS_LIBSTDCXX_ABI ${_value})
      endif()
    endforeach()
    if(INFINIOPS_LIBSTDCXX_ABI LESS 0)
      message(FATAL_ERROR "Unsupported effective libstdc++ ABI")
    endif()
  endif()
  file(MAKE_DIRECTORY "${include_root}/infini/ops")
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/AbiConfig.h.in"
    "${include_root}/infini/ops/abi_config.h" @ONLY)
  get_property(_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
  if("CUDA" IN_LIST _languages)
    set(_probe_source "${PROJECT_BINARY_DIR}/CMakeFiles/InfiniOpsAbi/validate.cu")
    set(_probe_cxx "${PROJECT_BINARY_DIR}/CMakeFiles/InfiniOpsAbi/validate.cc")
    file(WRITE "${_probe_source}"
      "#include \"${include_root}/infini/ops/abi_config.h\"\nint main() { return 0; }\n")
    # Imported InfiniRT declares cxx_std_17 even for a CUDA host consumer. The
    # probe project must enable CXX too, rather than losing those requirements.
    file(WRITE "${_probe_cxx}"
      "#include \"${include_root}/infini/ops/abi_config.h\"\nint infiniops_abi_cxx_probe() { return 0; }\n")
    unset(INFINIOPS_CUDA_ABI_MATCHES CACHE)
    try_compile(INFINIOPS_CUDA_ABI_MATCHES
      "${PROJECT_BINARY_DIR}/CMakeFiles/InfiniOpsAbi/cuda"
      SOURCES "${_probe_source}" "${_probe_cxx}"
      CMAKE_FLAGS "-DCMAKE_CUDA_STANDARD=17" "-DCMAKE_CXX_STANDARD=17"
      ${_abi_runtime_link}
      OUTPUT_VARIABLE _cuda_abi_log)
    if(NOT INFINIOPS_CUDA_ABI_MATCHES)
      message(FATAL_ERROR "InfiniOps CXX/CUDA standard-library ABI mismatch:\n${_cuda_abi_log}")
    endif()
  endif()
  set(INFINIOPS_CXX_STDLIB "${INFINIOPS_CXX_STDLIB}" PARENT_SCOPE)
  set(INFINIOPS_LIBSTDCXX_ABI "${INFINIOPS_LIBSTDCXX_ABI}" PARENT_SCOPE)
endfunction()

function(infiniops_apply_abi target visibility)
  target_compile_definitions(${target} ${visibility} INFINIOPS_REQUIRE_ABI_CONFIG=1)
  if(INFINIOPS_CXX_STDLIB STREQUAL "libstdc++")
    target_compile_definitions(${target} ${visibility}
      "_GLIBCXX_USE_CXX11_ABI=${INFINIOPS_LIBSTDCXX_ABI}")
  endif()
endfunction()
