cmake_minimum_required(VERSION 3.18)
project(InstalledMixedGraphConsumer LANGUAGES CXX)

# This is an independent consumer. No source-tree includes or provider objects.
find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
option(GRAPH_ENABLE_MODERN "Compile the candidate's public canonical RMS API" OFF)
option(GRAPH_LEGACY_ABI0 "Fixed old SDK only: it predates exported GNU ABI metadata" OFF)
set(GRAPH_DEVICE 0 CACHE STRING "CUDA visible device ordinal")
set(GRAPH_EXTERNAL_PROVIDER "" CACHE STRING "Exact RMS provider ID in the installed host registry")

if(GRAPH_LEGACY_ABI0 AND DEFINED InfiniOps_LIBSTDCXX_ABI)
  message(FATAL_ERROR "Candidate SDK exports its ABI; do not override it manually")
endif()
add_executable(installed_mixed_graph main.cc)
target_compile_features(installed_mixed_graph PRIVATE cxx_std_17)
target_link_libraries(installed_mixed_graph PRIVATE InfiniOps::infiniops CUDA::cudart)
if(GRAPH_LEGACY_ABI0)
  target_compile_definitions(installed_mixed_graph PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
endif()
if(GRAPH_ENABLE_MODERN)
  target_compile_definitions(installed_mixed_graph PRIVATE GRAPH_ENABLE_MODERN=1)
endif()

enable_testing()
foreach(_capture relaxed thread-local)
 foreach(_invocation saved-fields explicit-handle)
  add_test(NAME legacy_${_capture}_${_invocation} COMMAND installed_mixed_graph
    --mode legacy --capture-mode ${_capture} --invocation ${_invocation} --device ${GRAPH_DEVICE})
  if(GRAPH_ENABLE_MODERN)
    add_test(NAME modern_${_capture}_${_invocation} COMMAND installed_mixed_graph
      --mode modern --capture-mode ${_capture} --invocation ${_invocation} --device ${GRAPH_DEVICE})
  endif()
  if(GRAPH_EXTERNAL_PROVIDER)
    if(NOT GRAPH_ENABLE_MODERN)
      message(FATAL_ERROR "External canonical provider requires GRAPH_ENABLE_MODERN")
    endif()
    add_test(NAME external_${_capture}_${_invocation} COMMAND installed_mixed_graph
      --mode external --provider ${GRAPH_EXTERNAL_PROVIDER}
      --capture-mode ${_capture} --invocation ${_invocation} --device ${GRAPH_DEVICE})
  endif()
 endforeach()
endforeach()
add_test(NAME negative_missing_rms COMMAND "${CMAKE_COMMAND}"
  -DPROGRAM=$<TARGET_FILE:installed_mixed_graph> -DDEVICE=${GRAPH_DEVICE}
  -DKIND=missing-rms -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_failure.cmake")
if(GRAPH_ENABLE_MODERN)
  add_test(NAME negative_unknown_provider COMMAND "${CMAKE_COMMAND}"
    -DPROGRAM=$<TARGET_FILE:installed_mixed_graph> -DDEVICE=${GRAPH_DEVICE}
    -DKIND=unknown-provider -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_failure.cmake")
endif()
get_property(_graph_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${_graph_tests} PROPERTIES RUN_SERIAL TRUE)

# Artifact identity is supplied by the execution driver; this records the
# actual imported target and its exported ABI at configure time.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/consumer-sdk.txt" CONTENT
  "infiniops=$<TARGET_FILE:InfiniOps::infiniops>\nabi=${InfiniOps_LIBSTDCXX_ABI}\nmodern=${GRAPH_ENABLE_MODERN}\nlegacy_abi_override=${GRAPH_LEGACY_ABI0}\n")
