cmake_minimum_required(VERSION 3.20)
project(MetaxAddV2Conformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

if(InfiniOps_ENABLE_LM_COMPAT)
  # Linked FlashAttention in the dual SDK uses the Python host.
  add_library(metax_add_v2 SHARED main.cc)
  target_compile_definitions(metax_add_v2 PRIVATE INFINIOPS_METAX_ADD_PYTHON_HOST)
else()
  add_executable(metax_add_v2 main.cc)
endif()
include("../add_v2_common/Suites.cmake")
infiniops_attach_add_v2_cases(metax_add_v2)
target_link_libraries(metax_add_v2 PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
