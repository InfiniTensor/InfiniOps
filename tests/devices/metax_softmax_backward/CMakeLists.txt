cmake_minimum_required(VERSION 3.20)
project(MetaxSoftmaxBackwardConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "Select mxcc for the MetaX SoftmaxBackward kernel tests")
endif()
add_executable(metax_softmax_backward main.cc completion.cc)
target_link_libraries(metax_softmax_backward PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_softmax_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/softmax_backward")
target_link_options(metax_softmax_backward PRIVATE "-Wl,--wrap=mcLaunchKernel"
  "-Wl,--wrap=mcStreamSynchronize")
enable_testing()
add_test(NAME metax_softmax_backward COMMAND metax_softmax_backward)

option(INFINIOPS_TEST_METAX_SOFTMAX_BACKWARD_VISION
  "Check 8/16-head C500 mcDNN 1101 rebindings (requires over 3 GiB free)" OFF)
if(INFINIOPS_TEST_METAX_SOFTMAX_BACKWARD_VISION)
  target_sources(metax_softmax_backward PRIVATE vision.cc)
  target_compile_definitions(metax_softmax_backward PRIVATE INFINIOPS_TEST_METAX_SOFTMAX_BACKWARD_VISION)
endif()
