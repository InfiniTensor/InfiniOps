cmake_minimum_required(VERSION 3.20)
project(HygonVarlenD72 LANGUAGES CXX)

find_package(InfiniRT CONFIG REQUIRED)
find_package(InfiniOps CONFIG REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../../../providers/hygon/dtk/Runtime.cmake")
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT InfiniRT_WITH_HYGON OR InfiniRT_WITH_NVIDIA OR InfiniRT_WITH_METAX
    OR (_runtime AND NOT _runtime STREQUAL "dtk"))
  message(FATAL_ERROR "Attention conformance requires Hygon InfiniRT and a DTK InfiniOps SDK")
endif()

add_executable(hygon_varlen_d72 main.cc)
target_compile_features(hygon_varlen_d72 PRIVATE cxx_std_17)
target_include_directories(hygon_varlen_d72 PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_varlen_d72 PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")

# Configure this standalone consumer with the same opt-in as the SDK.
option(INFINIOPS_HYGON_TILE_ATTENTION "Test the optional gfx936 packed BF16 tiles" OFF)
if(INFINIOPS_HYGON_TILE_ATTENTION)
  add_executable(hygon_tiled_d72 tiled.cc)
  target_compile_features(hygon_tiled_d72 PRIVATE cxx_std_17)
  target_include_directories(hygon_tiled_d72 PRIVATE "${_hygon_dtk_include}")
  target_link_libraries(hygon_tiled_d72 PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")
endif()
