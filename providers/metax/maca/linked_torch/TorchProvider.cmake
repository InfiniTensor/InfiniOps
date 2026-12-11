include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")

function(infiniops_metax_linked_torch_libraries out)
  if(TARGET infiniops_build_settings)
    set(_abi "${INFINIOPS_LIBSTDCXX_ABI}")
  else()
    set(_abi "${InfiniOps_LIBSTDCXX_ABI}")
  endif()
  if(NOT InfiniRT_WITH_METAX OR NOT _abi STREQUAL "1" OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "MetaX linked Torch requires a MACA InfiniRT SDK on Linux with libstdc++ ABI 1")
  endif()
  foreach(_input IN ITEMS METAX_LINKED_TORCH_ROOT METAX_LINKED_BRIDGE_ROOT METAX_LINKED_SDK_ROOT)
    if(NOT IS_DIRECTORY "${${_input}}")
      message(FATAL_ERROR "Supply an existing ${_input}")
    endif()
  endforeach()
  infiniops_verify_maca_sdk("${METAX_LINKED_SDK_ROOT}")
  set(${out}
    "${METAX_LINKED_TORCH_ROOT}/lib/libc10.so" "${METAX_LINKED_TORCH_ROOT}/lib/libc10_cuda.so"
    "${METAX_LINKED_TORCH_ROOT}/lib/libtorch_cpu.so" "${METAX_LINKED_TORCH_ROOT}/lib/libtorch_cuda.so"
    PARENT_SCOPE)
endfunction()

function(infiniops_configure_metax_linked_torch target)
  target_include_directories(${target} SYSTEM PRIVATE
    "${METAX_LINKED_TORCH_ROOT}/include" "${METAX_LINKED_TORCH_ROOT}/include/torch/csrc/api/include"
    "${METAX_LINKED_SDK_ROOT}/include" "${METAX_LINKED_SDK_ROOT}/include/mcr" "${METAX_LINKED_BRIDGE_ROOT}/include")
  target_compile_options(${target} PRIVATE -fvisibility=hidden -O0)
  target_compile_definitions(${target} PRIVATE USE_MACA=1 WITH_METAX=1 WITH_CPU=1)
  if(CMAKE_CXX_COMPILER MATCHES "mxcc")
    find_program(METAX_LINKED_HOST_CXX NAMES g++ REQUIRED)
    set(_launcher "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/host-cxx.sh")
    set_property(TARGET ${target} PROPERTY CXX_COMPILER_LAUNCHER
      "/bin/sh;${_launcher};${METAX_LINKED_HOST_CXX}")
    get_target_property(_sources ${target} INFINIOPS_PROVIDER_SOURCES)
    set_property(SOURCE ${_sources} APPEND PROPERTY OBJECT_DEPENDS "${_launcher}")
  endif()
endfunction()
