cmake_minimum_required(VERSION 3.20)
project(MetaxCastAccumulateConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern ProviderSDK)
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select mxcc and a MACA InfiniOps SDK")
endif()

add_executable(metax_cast_accumulate main.cc)
target_link_libraries(metax_cast_accumulate PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_cast_accumulate
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/cast_accumulate")
target_link_options(metax_cast_accumulate PRIVATE "-Wl,--wrap=mcLaunchKernel,--wrap=mcCtxGetId")

enable_testing()
add_test(NAME metax_cast_accumulate COMMAND metax_cast_accumulate)
