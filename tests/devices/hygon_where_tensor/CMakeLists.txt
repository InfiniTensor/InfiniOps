cmake_minimum_required(VERSION 3.20)
project(HygonWhereTensor LANGUAGES CXX)

find_package(InfiniRT CONFIG REQUIRED)
find_package(InfiniOps CONFIG REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../../../providers/hygon/dtk/Runtime.cmake")
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT InfiniRT_WITH_HYGON OR InfiniRT_WITH_NVIDIA OR InfiniRT_WITH_METAX
    OR (_runtime AND NOT _runtime STREQUAL "dtk"))
  message(FATAL_ERROR "WhereTensor requires Hygon InfiniRT and a DTK InfiniOps SDK")
endif()

add_executable(hygon_where_tensor main.cc)
target_compile_features(hygon_where_tensor PRIVATE cxx_std_17)
target_include_directories(hygon_where_tensor PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_where_tensor PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")
add_test(NAME hygon_where_tensor COMMAND hygon_where_tensor)
