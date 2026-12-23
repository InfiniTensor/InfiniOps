cmake_minimum_required(VERSION 3.18)
project(MetaXAttentionConsumer LANGUAGES CXX)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(ATTENTION_SUITE_SOURCE "" CACHE PATH "InfiniOps source with the shared tensor fixtures")
option(METAX_ATTENTION_NATIVE_REFERENCE "Compile frozen native operators as the reference" OFF)
option(METAX_ATTENTION_PYTHON_PROCESS "Build a shared fixture entry point for the linked SDK" OFF)
set(METAX_ATTENTION_REFERENCE_ABI "0" CACHE STRING "ABI of the reference InfiniRT SDK")
set(_fixtures "${CMAKE_CURRENT_BINARY_DIR}/attention_cases.inc")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/generate_cases.py"
  "${ATTENTION_SUITE_SOURCE}" "${_fixtures}" RESULT_VARIABLE _result)
if(NOT _result STREQUAL "0")
  message(FATAL_ERROR "Cannot generate the shared attention fixtures: ${_result}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/generate_cases.py"
  "${ATTENTION_SUITE_SOURCE}/tools/generate_suites.py"
  "${ATTENTION_SUITE_SOURCE}/tools/generate_contracts.py"
  "${ATTENTION_SUITE_SOURCE}/suites/generators/attention.py")
foreach(_fixture position/rotary_embedding attention/reshape_and_cache_flash creation/fill
    indexing/embedding reduction/softmax)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${ATTENTION_SUITE_SOURCE}/contracts/${_fixture}.json"
    "${ATTENTION_SUITE_SOURCE}/suites/${_fixture}.json")
endforeach()

if(METAX_ATTENTION_PYTHON_PROCESS)
  add_library(metax_attention_consumer SHARED main.cc)
  target_compile_definitions(metax_attention_consumer PRIVATE METAX_ATTENTION_PYTHON_PROCESS=1)
else()
  add_executable(metax_attention_consumer main.cc)
endif()
target_include_directories(metax_attention_consumer PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(metax_attention_consumer PRIVATE cxx_std_17)
if(METAX_ATTENTION_NATIVE_REFERENCE)
  find_package(InfiniRT CONFIG REQUIRED)
  target_include_directories(metax_attention_consumer PRIVATE "${METAX_ATTENTION_FIXED_SOURCE}/src")
  target_compile_definitions(metax_attention_consumer PRIVATE
    METAX_ATTENTION_NATIVE_REFERENCE=1 WITH_METAX=1 _GLIBCXX_USE_CXX11_ABI=${METAX_ATTENTION_REFERENCE_ABI})
  target_compile_options(metax_attention_consumer PRIVATE -x maca -std=c++17)
  target_link_libraries(metax_attention_consumer PRIVATE InfiniRT::infinirt)
else()
  find_package(InfiniOps CONFIG REQUIRED)
  target_link_libraries(metax_attention_consumer PRIVATE InfiniOps::infiniops)
endif()
