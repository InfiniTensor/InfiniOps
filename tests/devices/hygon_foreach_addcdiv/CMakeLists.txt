cmake_minimum_required(VERSION 3.18)
project(HygonForeachAddcdiv LANGUAGES CXX)

find_package(InfiniRT CONFIG REQUIRED)
find_package(InfiniOps CONFIG REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../../../providers/hygon/dtk/Runtime.cmake")
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT InfiniRT_WITH_HYGON OR InfiniRT_WITH_NVIDIA OR InfiniRT_WITH_METAX
    OR (_runtime AND NOT _runtime STREQUAL "dtk"))
  message(FATAL_ERROR "The foreach Addcdiv fixture requires the installed Hygon SDK and DTK runtime")
endif()

add_executable(hygon_foreach_addcdiv main.cc)
target_compile_features(hygon_foreach_addcdiv PRIVATE cxx_std_17)
target_include_directories(hygon_foreach_addcdiv PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_foreach_addcdiv PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")
# The DTK toolkit exports an unused CUDA driver stub through its CMake targets.
target_link_options(hygon_foreach_addcdiv PRIVATE -Wl,--as-needed)
