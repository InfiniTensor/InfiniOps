include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
set(_ordered_ln_tiles)
if(INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592")
  set(_ordered_ln_tiles -DINFINIOPS_CAMBRICON_ORDERED_LN_TILES)
endif()
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-layer-norm-training.o")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS ${_ordered_ln_tiles} -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/kernel.h")
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_layer_norm_training_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_layer_norm_training_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
  NAME cambricon_bang_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_training
  SOURCES provider.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_layer_norm_training_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_layer_norm_training APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/kernel.h" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu")
