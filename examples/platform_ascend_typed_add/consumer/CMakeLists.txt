cmake_minimum_required(VERSION 3.18)
project(AscendTypedAddConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../provider-package.cmake")
add_executable(ascend_typed_add main.cc)
target_include_directories(ascend_typed_add PRIVATE "${ASCEND_TYPED_ADD_CANN}/include")
infiniops_assemble_provider_packages(TARGET ascend_typed_add
  PACKAGES infiniops_package_ascend_typed_add)
