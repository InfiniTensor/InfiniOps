cmake_minimum_required(VERSION 3.20)
project(HygonRepeatSum LANGUAGES CXX)

find_package(InfiniRT CONFIG REQUIRED)
find_package(InfiniOps CONFIG REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../../../providers/hygon/dtk/Runtime.cmake")
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT InfiniRT_WITH_HYGON OR InfiniRT_WITH_NVIDIA OR InfiniRT_WITH_METAX
    OR (_runtime AND NOT _runtime STREQUAL "dtk"))
  message(FATAL_ERROR "Sum conformance requires Hygon InfiniRT and a DTK InfiniOps SDK")
endif()

add_executable(hygon_sum_repeat main.cc)
target_compile_features(hygon_sum_repeat PRIVATE cxx_std_17)
target_include_directories(hygon_sum_repeat PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_sum_repeat PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")

add_executable(hygon_sum_owner stream_owner.cc)
target_compile_features(hygon_sum_owner PRIVATE cxx_std_17)
target_include_directories(hygon_sum_owner PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_sum_owner PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}" ${CMAKE_DL_LIBS})
set_target_properties(hygon_sum_owner PROPERTIES ENABLE_EXPORTS ON)

add_executable(hygon_sum_rows ordered_rows.cc)
target_compile_features(hygon_sum_rows PRIVATE cxx_std_17)
target_include_directories(hygon_sum_rows PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_sum_rows PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")

add_executable(hygon_sum_gqa ordered_gqa.cc)
target_compile_features(hygon_sum_gqa PRIVATE cxx_std_17)
target_include_directories(hygon_sum_gqa PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_sum_gqa PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")
