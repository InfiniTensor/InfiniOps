if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MACA paged attention requires the MACA runtime and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_paged_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/paged_causal_prefill attention/paged_causal_decode
    attention/write_paged_kv
  PRIVATE_HEADERS ../../../common/cuda_style/paged_attention/plan.h
    ../../../common/cuda_style/paged_attention/submit.cuh ../training_backend.h
  SOURCES paged.cc LANGUAGES CXX CUDA_RUNTIME maca LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_paged_attention PRIVATE -x maca -std=c++17)
