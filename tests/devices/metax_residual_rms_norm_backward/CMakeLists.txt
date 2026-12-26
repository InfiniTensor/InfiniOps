cmake_minimum_required(VERSION 3.20)
project(MetaxResidualRmsNormBackward LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
add_executable(metax_residual_rms_norm_backward main.cc)
target_link_libraries(metax_residual_rms_norm_backward PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_residual_rms_norm_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/ops/normalization/residual_rms_norm_backward/rows.cc")
infiniops_attach_provider(TARGET metax_residual_rms_norm_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/ops/normalization/residual_rms_norm_backward/paired.cc")
infiniops_attach_provider(TARGET metax_residual_rms_norm_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/ops/normalization/residual_rms_norm/rows.cc")
target_link_options(metax_residual_rms_norm_backward PRIVATE "-Wl,--wrap=mcLaunchKernel" "-Wl,--wrap=mcCtxGetId")
enable_testing()
add_test(NAME metax_residual_rms_norm_backward COMMAND metax_residual_rms_norm_backward)
