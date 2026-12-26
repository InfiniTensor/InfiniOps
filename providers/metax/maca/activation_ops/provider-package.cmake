if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Activation operators require MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_activation_ops ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/sigmoid_backward activation/softplus activation/softplus_backward
    reduction/cumsum movement/flip_axis arithmetic/clamp_scalar arithmetic/is_inf arithmetic/is_nan
  PRIVATE_HEADERS ../training_backend.h ../mask_plan.h ../common/primary_handle.h
    ../../../common/cuda_style/activation_ops/activation_ops.cuh
    ../../../common/cuda_style/activation_ops/axis_transform.cuh
    ../../../common/cuda_style/activation_ops/classify_clamp.cuh
  SOURCES activation_ops.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_activation_ops PRIVATE -x maca -std=c++17)
