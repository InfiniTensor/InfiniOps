if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX ordered RMSNorm training requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_ordered_rms_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/ordered_rms_norm normalization/ordered_rms_norm_backward
    reduction/sum arithmetic/sqrt arithmetic/div_tensor
  PRIVATE_HEADERS ../../../common/workspace.h ../common/primary_handle.h ../stream_context.h
    ../ops/normalization/residual_rms_norm/row_math.h
  SOURCES provider.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_ordered_rms_training PRIVATE -x maca -std=c++17 -ffp-contract=off)
