cmake_minimum_required(VERSION 3.20)
project(HygonAdamWConformance LANGUAGES CXX)
find_package(InfiniRT CONFIG REQUIRED)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
include("${CMAKE_CURRENT_LIST_DIR}/../../../providers/hygon/dtk/Runtime.cmake")
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT InfiniRT_WITH_HYGON OR InfiniRT_WITH_NVIDIA OR InfiniRT_WITH_METAX
    OR (_runtime AND NOT _runtime STREQUAL "dtk"))
  message(FATAL_ERROR "AdamW requires Hygon InfiniRT and a DTK InfiniOps SDK")
endif()
add_executable(hygon_adamw main.cc)
target_compile_features(hygon_adamw PRIVATE cxx_std_17)
target_include_directories(hygon_adamw PRIVATE "${_hygon_dtk_include}")
target_link_libraries(hygon_adamw PRIVATE InfiniOps::infiniops "${_hygon_dtk_cudart}")
# The HIP device guard is registered by libtorch_hip's static initializers.
# Unlike a Python client, this standalone test does not import torch first.
set(INFINIOPS_ATEN_TORCH "" CACHE PATH "DTK torch package used by the SDK")
find_library(_torch_hip NAMES torch_hip PATHS "${INFINIOPS_ATEN_TORCH}/lib" NO_DEFAULT_PATH REQUIRED)
target_link_libraries(hygon_adamw PRIVATE "-Wl,--no-as-needed" "${_torch_hip}" "-Wl,--as-needed")
