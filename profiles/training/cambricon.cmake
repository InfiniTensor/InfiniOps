# Use as a CMake initial cache on an empty build tree. Input roots are
# provided by the caller. The common root contains both source and build.
foreach(_var IN ITEMS NEUWARE_HOME RT_ROOT PINNED_OPS MLU_BUILD_ROOT)
  if(NOT IS_DIRECTORY "$ENV{${_var}}")
    message(FATAL_ERROR "Set ${_var} to the corresponding existing directory")
  endif()
  file(REAL_PATH "$ENV{${_var}}" _${_var})
endforeach()
set(CMAKE_PREFIX_PATH "${_RT_ROOT}" CACHE STRING "")
set(CMAKE_BUILD_TYPE Release CACHE STRING "")
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON CACHE BOOL "")
set(BUILD_TESTING OFF CACHE BOOL "")
set(INFINIOPS_CAMBRICON_BANG_REPRO_ROOT "${_MLU_BUILD_ROOT}" CACHE PATH "")
set(CMAKE_CXX_FLAGS "-ffile-prefix-map=${_MLU_BUILD_ROOT}=." CACHE STRING "")
set(INFINIOPS_CAMBRICON_ACTIVATION_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_ADD_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_ARGMAX_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_BANG_ARCH "mtp_592" CACHE STRING "")
set(INFINIOPS_CAMBRICON_BIAS_ADD_CNNL "OFF" CACHE BOOL "")
set(INFINIOPS_CAMBRICON_EMBEDDING_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_FILL_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_FUSED_RMS_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_GEMM_FULL_FP32 "ON" CACHE BOOL "")
set(INFINIOPS_CAMBRICON_GRAPH_PROFILE "bf16-decode-v1" CACHE STRING "")
set(INFINIOPS_CAMBRICON_KV_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_MUL_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_RMS_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_ROTARY_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_SAMPLING_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_SILU_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_CAMBRICON_TRIANGULAR_PINNED_OPS "${_PINNED_OPS}" CACHE PATH "")
set(INFINIOPS_ENABLE_BUILTIN_CPU "OFF" CACHE BOOL "")
set(INFINIOPS_ENABLE_LEGACY "OFF" CACHE BOOL "")
set(INFINIOPS_PLATFORM_PACKAGES
  "cambricon/bang/activations"
  "cambricon/bang/add"
  "cambricon/bang/argmax"
  "cambricon/bang/cat"
  "cambricon/bang/fill"
  "cambricon/bang/fused_add_rms_norm"
  "cambricon/bang/index_pairs"
  "cambricon/bang/integer_pointwise"
  "cambricon/bang/masked_fill_prefix_tensor"
  "cambricon/bang/max_dim"
  "cambricon/bang/maxpool_backward"
  "cambricon/bang/mul"
  "cambricon/bang/mul_scalar"
  "cambricon/bang/optimizer_scalar"
  "cambricon/bang/patch_conv"
  "cambricon/bang/reshape_and_cache_flash"
  "cambricon/bang/rms_norm"
  "cambricon/bang/rotary_cache"
  "cambricon/bang/rotary_embedding"
  "cambricon/bang/sampling"
  "cambricon/bang/silu_and_mul"
  "cambricon/bang/silu_and_mul_staged"
  "cambricon/bang/threshold_backward"
  "cambricon/bang/triangular"
  "cambricon/bang/vision_pooling"
  "cambricon/cnnl/adamw_pointwise"
  "cambricon/cnnl/arange"
  "cambricon/cnnl/batch_norm_inference"
  "cambricon/cnnl/batch_norm_training"
  "cambricon/cnnl/cast"
  "cambricon/cnnl/conv2d"
  "cambricon/cnnl/convolution_backward"
  "cambricon/cnnl/copy"
  "cambricon/cnnl/div_tensor"
  "cambricon/cnnl/embedding"
  "cambricon/cnnl/embedding_dense_backward"
  "cambricon/cnnl/flash_attn_varlen_func"
  "cambricon/cnnl/flash_attn_with_kvcache"
  "cambricon/cnnl/gemm"
  "cambricon/cnnl/layer_norm_backward"
  "cambricon/cnnl/masked_fill_scalar"
  "cambricon/cnnl/mse"
  "cambricon/cnnl/mul_integer"
  "cambricon/cnnl/silu_and_mul_staged_v2"
  "cambricon/cnnl/softmax"
  "cambricon/cnnl/softmax_backward"
  "cambricon/cnnl/sum"
  "cambricon/cnnl/take"
  "cambricon/cnnl/training_pointwise"
  "cambricon/cnnl/trigonometric"
  CACHE STRING "")
