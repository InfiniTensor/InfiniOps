set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-prefix-mask.o")
add_custom_command(
    OUTPUT "${_obj}"
    COMMAND "$ENV{NEUWARE_HOME}/bin/cncc" -c --bang-mlu-arch=mtp_592 -O3 -fPIC -std=c++17
            -I$ENV{NEUWARE_HOME}/include "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" -o "${_obj}"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu"
    VERBATIM)
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_prefix_mask_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_prefix_mask_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
    NAME cambricon_bang_masked_fill_prefix_tensor ROOT "${CMAKE_CURRENT_LIST_DIR}"
    PRIVATE_HEADERS kernel.mlu
    REQUIRES_CONTRACTS movement/masked_fill_prefix_tensor SOURCES prefix.cc LANGUAGES CXX
    LINK_LIBRARIES infiniops_cambricon_prefix_mask_kernel InfiniRT::BackendRuntime)
