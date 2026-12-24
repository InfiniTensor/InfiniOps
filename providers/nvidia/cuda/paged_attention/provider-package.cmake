if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CUDA paged attention requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_paged_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/paged_causal_prefill attention/paged_causal_decode
    attention/write_paged_kv
  PRIVATE_HEADERS ../../../common/cuda_style/paged_attention/plan.h
    ../../../common/cuda_style/paged_attention/submit.cuh ../training_backend.h ../common/checked_context.cuh
  SOURCES paged.cu LANGUAGES CUDA LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
