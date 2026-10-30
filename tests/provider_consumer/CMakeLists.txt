cmake_minimum_required(VERSION 3.18)
project(InstalledProviderSDKConsumer LANGUAGES CXX)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(InfiniOps CONFIG REQUIRED)
if(NOT EXISTS "${PROVIDER_SOURCE}")
  message(FATAL_ERROR "Pass one external provider file as PROVIDER_SOURCE")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROVIDER_SOURCE}" "${InfiniOps_PROVIDER_ASSEMBLER}")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${InfiniOps_PROVIDER_ASSEMBLER}"
  --output "${CMAKE_CURRENT_BINARY_DIR}/assembly.cc" "${PROVIDER_SOURCE}"
  RESULT_VARIABLE _result)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR "Provider assembly failed")
endif()
add_executable(provider_consumer main.cc "${PROVIDER_SOURCE}"
  "${CMAKE_CURRENT_BINARY_DIR}/assembly.cc")
target_link_libraries(provider_consumer PRIVATE InfiniOps::ProviderSDK)
