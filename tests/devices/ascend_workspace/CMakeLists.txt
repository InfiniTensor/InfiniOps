cmake_minimum_required(VERSION 3.20)
project(AscendWorkspaceRelease LANGUAGES CXX)

set(ASCEND_WORKSPACE_PINNED_SOURCE "" CACHE PATH "The original 1ca4777 InfiniOps src directory")
set(_common "${CMAKE_CURRENT_LIST_DIR}/../../../providers/ascend/aclnn/common")
include("${_common}/PinnedInputs.cmake")
infiniops_stage_ascend_aclnn_inputs("${ASCEND_WORKSPACE_PINNED_SOURCE}" "${CMAKE_CURRENT_BINARY_DIR}/pinned")

enable_testing()
add_executable(ascend_workspace_faults faults.cc)
target_compile_features(ascend_workspace_faults PRIVATE cxx_std_17)
target_compile_definitions(ascend_workspace_faults PRIVATE NDEBUG)
target_include_directories(ascend_workspace_faults PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/fake" "${CMAKE_CURRENT_BINARY_DIR}/pinned")
add_test(NAME ascend_workspace_faults COMMAND ascend_workspace_faults)
add_test(NAME ascend_workspace_without_ri COMMAND ascend_workspace_faults without-ri)

set(ASCEND_WORKSPACE_CANN "" CACHE PATH "CANN directory for the real RI capture smoke test")
if(ASCEND_WORKSPACE_CANN)
  add_executable(ascend_workspace_graph graph.cc)
  target_compile_features(ascend_workspace_graph PRIVATE cxx_std_17)
  target_compile_definitions(ascend_workspace_graph PRIVATE NDEBUG)
  target_include_directories(ascend_workspace_graph PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/pinned" "${ASCEND_WORKSPACE_CANN}/include")
  target_link_libraries(ascend_workspace_graph PRIVATE
    "${ASCEND_WORKSPACE_CANN}/lib64/libascendcl.so" ${CMAKE_DL_LIBS})
endif()

option(ASCEND_WORKSPACE_TEST_F43_RMS "Build the installed F43 RMSNorm graph fixture" OFF)
if(ASCEND_WORKSPACE_TEST_F43_RMS)
  if(NOT ASCEND_WORKSPACE_CANN)
    message(FATAL_ERROR "The F43 RMSNorm graph fixture requires ASCEND_WORKSPACE_CANN")
  endif()
  find_package(InfiniOps CONFIG REQUIRED COMPONENTS Legacy)
  add_executable(ascend_workspace_f43_rms_graph rms_graph.cc)
  target_compile_features(ascend_workspace_f43_rms_graph PRIVATE cxx_std_17)
  target_compile_definitions(ascend_workspace_f43_rms_graph PRIVATE NDEBUG)
  target_include_directories(ascend_workspace_f43_rms_graph PRIVATE "${ASCEND_WORKSPACE_CANN}/include")
  target_link_libraries(ascend_workspace_f43_rms_graph PRIVATE InfiniOps::infiniops
    InfiniRT::infinirt "${ASCEND_WORKSPACE_CANN}/lib64/libascendcl.so")
endif()
