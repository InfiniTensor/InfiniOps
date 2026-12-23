cmake_minimum_required(VERSION 3.20)
project(AscendMatmulConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)

set(_suite_file "${InfiniOps_SUITE_DIR}/matmul.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_suite_file}")
file(READ "${_suite_file}" _suite)
function(matmul_fixture_array output tensor field)
  string(JSON value GET "${_suite}" cases 0 "${tensor}" "${field}")
  string(REPLACE "[" "{" value "${value}")
  string(REPLACE "]" "}" value "${value}")
  set(${output} "${value}" PARENT_SCOPE)
endfunction()
foreach(tensor IN ITEMS input other out)
  matmul_fixture_array(${tensor}_shape ${tensor} shape)
  matmul_fixture_array(${tensor}_values ${tensor} values)
endforeach()
matmul_fixture_array(expected out expected)
file(CONFIGURE OUTPUT matmul_fixture.h CONTENT [=[
#pragma once
namespace infini::ops::testing::matmul_fixture {
inline const Tensor::Shape input_shape = @input_shape@;
inline const Tensor::Shape other_shape = @other_shape@;
inline const Tensor::Shape out_shape = @out_shape@;
inline constexpr std::initializer_list<float> input = @input_values@;
inline constexpr std::initializer_list<float> other = @other_values@;
inline constexpr std::initializer_list<float> out = @out_values@;
inline constexpr std::initializer_list<float> expected = @expected@;
}
]=] @ONLY)

add_executable(ascend_matmul main.cc)
target_compile_features(ascend_matmul PRIVATE cxx_std_17)
target_include_directories(ascend_matmul PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(ascend_matmul PRIVATE InfiniOps::infiniops)

set(INFINIOPS_ASCEND_TEST_CANN "" CACHE PATH "CANN toolkit for native context checks")
if(INFINIOPS_ASCEND_TEST_CANN)
  add_executable(ascend_matmul_context context_owner.cc)
  target_compile_features(ascend_matmul_context PRIVATE cxx_std_17)
  target_include_directories(ascend_matmul_context PRIVATE "${INFINIOPS_ASCEND_TEST_CANN}/include")
  target_link_libraries(ascend_matmul_context PRIVATE InfiniOps::infiniops
    "${INFINIOPS_ASCEND_TEST_CANN}/lib64/libascendcl.so")
endif()
