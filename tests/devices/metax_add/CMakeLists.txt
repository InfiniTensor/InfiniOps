cmake_minimum_required(VERSION 3.20)
project(MetaxAddConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

if(InfiniOps_ENABLE_LM_COMPAT)
  # Linked FlashAttention in the dual SDK uses the Python host.
  add_library(metax_add SHARED main.cc)
  target_compile_definitions(metax_add PRIVATE INFINIOPS_METAX_ADD_PYTHON_HOST)
else()
  add_executable(metax_add main.cc)
endif()
include("../add_common/Suites.cmake")
infiniops_attach_add_cases(metax_add)
target_link_libraries(metax_add PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
