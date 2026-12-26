cmake_minimum_required(VERSION 3.20)
project(MetaxLayerNormBackwardConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "Select mxcc for the MetaX LayerNormBackward kernel tests")
endif()
add_executable(metax_layer_norm_backward main.cc)
target_link_libraries(metax_layer_norm_backward PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_layer_norm_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/layer_norm_training")
target_link_options(metax_layer_norm_backward PRIVATE "-Wl,--wrap=mcLaunchKernel")
enable_testing()
add_test(NAME metax_layer_norm_backward COMMAND metax_layer_norm_backward)
