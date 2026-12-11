cmake_minimum_required(VERSION 3.18)
project(InstalledComposedAttention LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
if(NOT InfiniOps_ENABLE_LM_COMPAT OR NOT InfiniOps_ENABLE_NVIDIA)
  message(FATAL_ERROR "This consumer requires the installed NVIDIA LM SDK")
endif()
find_package(CUDAToolkit REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../provider-package.cmake")
add_executable(composed_attention main.cc)
target_link_libraries(composed_attention PRIVATE CUDA::cudart)
infiniops_assemble_provider_packages(TARGET composed_attention
  PACKAGES infiniops_package_external_composed_attention)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME composed_attention_metadata COMMAND composed_attention --metadata-only)
  set_tests_properties(composed_attention_metadata PROPERTIES
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
endif()
