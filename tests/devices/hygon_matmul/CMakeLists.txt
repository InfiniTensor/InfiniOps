cmake_minimum_required(VERSION 3.20)
project(HygonMatmul LANGUAGES CXX)

find_package(InfiniRT CONFIG REQUIRED)
find_package(InfiniOps CONFIG REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../../../providers/hygon/dtk/Runtime.cmake")
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT InfiniRT_WITH_HYGON OR InfiniRT_WITH_NVIDIA OR InfiniRT_WITH_METAX
    OR (_runtime AND NOT _runtime STREQUAL "dtk"))
  message(FATAL_ERROR "Matmul tests require Hygon InfiniRT and DTK InfiniOps")
endif()

foreach(_case IN ITEMS broadcast scores)
  add_executable(hygon_matmul_${_case} ${_case}.cc)
  target_compile_features(hygon_matmul_${_case} PRIVATE cxx_std_17)
  target_include_directories(hygon_matmul_${_case} PRIVATE "${_hygon_dtk_include}")
  target_link_libraries(hygon_matmul_${_case} PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")
endforeach()
