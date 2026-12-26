cmake_minimum_required(VERSION 3.18)
project(HygonGatedActivation LANGUAGES CXX)

find_package(InfiniRT CONFIG REQUIRED)
find_package(InfiniOps CONFIG REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../../../providers/hygon/dtk/Runtime.cmake")
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT InfiniRT_WITH_HYGON OR InfiniRT_WITH_NVIDIA OR InfiniRT_WITH_METAX
    OR (_runtime AND NOT _runtime STREQUAL "dtk"))
  message(FATAL_ERROR "The gated activation fixture requires the installed Hygon SDK and DTK runtime")
endif()

add_executable(hygon_gated_activation main.cc)
target_compile_features(hygon_gated_activation PRIVATE cxx_std_17)
target_include_directories(hygon_gated_activation PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_gated_activation PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")
# The DTK toolkit exports an unused CUDA driver stub through its CMake targets.
target_link_options(hygon_gated_activation PRIVATE -Wl,--as-needed)
