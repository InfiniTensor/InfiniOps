# Explicit development experiments. These targets and headers are never
# installed, and are not required by the minimal source/SDK consumer workflow.
add_executable(infiniops_owned_tensor_metadata_tests
  owned_metadata/test_owned_tensor_metadata.cc)
target_compile_features(infiniops_owned_tensor_metadata_tests PRIVATE cxx_std_17)
target_include_directories(infiniops_owned_tensor_metadata_tests PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/owned_metadata")
target_link_libraries(infiniops_owned_tensor_metadata_tests PRIVATE InfiniRT::infinirt)
add_test(NAME experiment_owned_tensor_metadata COMMAND infiniops_owned_tensor_metadata_tests)
