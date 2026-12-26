include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-offset-rms-training.o")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/kernel.h")
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_offset_rms_training_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_offset_rms_training_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
  NAME cambricon_bang_offset_rms_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm_with_stats normalization/rms_norm_backward
    normalization/residual_rms_norm normalization/residual_rms_norm_backward
  SOURCES provider.cc LANGUAGES CXX
  PRIVATE_HEADERS kernel.h kernel.mlu ../common/Toolchain.cmake
  LINK_LIBRARIES infiniops_cambricon_offset_rms_training_kernel InfiniRT::BackendRuntime)
