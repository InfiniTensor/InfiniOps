if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX training LayerNorm requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX training LayerNorm requires mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/layer_norm_training normalization/layer_norm_backward
  PRIVATE_HEADERS packed_forward.cuh vision_backward.cuh ../training_backend.h ../../../common/cuda_style/layer_norm_training/kernel.cuh
  SOURCES layer_norm_training.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_layer_norm_training PRIVATE -x maca -std=c++17)

# Offer only the row-pair forward to the offline selector. A matching
# deployment record is still required. Backward keeps its original policy.
option(INFINIOPS_METAX_LAYERNORM_PACKED_TUNING
       "Allow calibrated BF16 LayerNorm row pairs in next deployment tables" OFF)
if(INFINIOPS_METAX_LAYERNORM_PACKED_TUNING)
  set_property(TARGET infiniops_package_metax_maca_layer_norm_training APPEND
    PROPERTY INFINIOPS_TUNING_IDS
    "metax.maca.layer_norm_training.packed:a977ecfa1359662818e12f4eb2819b34f6aedde277660a5e253cc498edcf0eca")
endif()
