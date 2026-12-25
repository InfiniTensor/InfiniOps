if(NOT INFINIOPS_ENABLE_LM_COMPAT)
  message(FATAL_ERROR "The complete NVIDIA recipe requires INFINIOPS_ENABLE_LM_COMPAT")
endif()
if(NOT INFINIOPS_ENABLE_LEGACY OR NOT INFINIOPS_ENABLE_BUILTIN_CPU)
  message(FATAL_ERROR "The fixed LM recipe requires legacy and the built-in CPU provider")
endif()
option(INFINIOPS_LM_BORROWED_ADD "Use the pinned private Add execution adapter (OFF restores the original concrete type)" ON)
option(INFINIOPS_LM_BORROWED_RMS "Use the pinned private RMSNorm execution adapter (OFF restores the original concrete type)" ON)
option(INFINIOPS_LM_RMS_PREPARED_METADATA "Use pinned private owning RMSNorm preparation metadata when the borrowed adapter is enabled" ON)
option(INFINIOPS_LM_FUSED_RMS "Use the audited private RMSNorm legacy object storage factory (OFF preserves the existing object-only Plan path)" ON)
option(INFINIOPS_LM_SHARED_COPY_METADATA "Share immutable NVIDIA Copy preparation metadata between live prepared objects" ON)
option(INFINIOPS_LM_FUSED_GRAPH_OBJECTS "Use audited private storage for eight pinned NVIDIA Graph operator routes" ON)
option(INFINIOPS_LM_USE_MIGRATED_PROVIDERS "Enable all migrated providers for the enabled fixed LM backends" OFF)
option(INFINIOPS_LM_NVIDIA_LINEAR "Add migrated NVIDIA linear-layer bindings to the CPU LM recipe" OFF)
if(INFINIOPS_LM_NVIDIA_LINEAR)
  if(INFINIOPS_ENABLE_NVIDIA OR NOT InfiniRT_WITH_NVIDIA OR NOT InfiniRT_WITH_CPU)
    message(FATAL_ERROR "The LM linear subset requires CPU+NVIDIA RT and excludes the full NVIDIA recipe")
  endif()
  set(_lm_linear_routes NVIDIA_ADD NVIDIA_GEMM NVIDIA_COPY)
  set(_lm_linear_args --nvidia-linear)
endif()
list(APPEND _legacy_contract_profiles infini_lm)
set(_fixed_source_view "${PROJECT_BINARY_DIR}/generated/fixed-inputs")
set(_infiniops_profile_rt_revision "cd1d48258f0a6b8d9f66111d5d6cb1664205e78d")
# InfiniLM 0089e459 pins InfiniCore b664511e, whose CPU runtime exports
# the graph API. Keep the frozen CUDA recipe on its original toolchain.
if(NOT INFINIOPS_ENABLE_NVIDIA AND InfiniRT_WITH_CPU AND
   (INFINIOPS_PINNED_RT_REVISION STREQUAL "d648fe2667e3ff94c9b235e51e1bf36f523a0390" OR
    INFINIOPS_PINNED_RT_REVISION STREQUAL "ae83a0ce092add678776ef9399c9f7794e3069aa"))
  set(_infiniops_profile_rt_revision "${INFINIOPS_PINNED_RT_REVISION}")
endif()

# Each route binds an opt-in switch, a standalone package and one or more
# basenames shared by frozen registrations and their legacy adapters. Use
# operator@slot for a nonzero slot. Native CUDA units can follow the label.
set(_lm_direct_routes)
macro(infiniops_lm_direct_route route package adapter description)
  option(INFINIOPS_LM_DIRECT_${route} "Use the standalone ${description} provider in the fixed LM SDK" OFF)
  if("${route}" IN_LIST _lm_linear_routes)
    set(INFINIOPS_LM_DIRECT_${route} ON)
  endif()
  if(INFINIOPS_LM_USE_MIGRATED_PROVIDERS AND
      ("${route}" MATCHES "^CPU_" OR (INFINIOPS_ENABLE_NVIDIA AND "${route}" MATCHES "^NVIDIA_")))
    # Resolve the full recipe for this configure without changing individual cache options.
    set(INFINIOPS_LM_DIRECT_${route} ON)
  endif()
  if(INFINIOPS_LM_DIRECT_${route})
    if("${route}" MATCHES "^NVIDIA_")
      if(NOT INFINIOPS_ENABLE_NVIDIA AND NOT "${route}" IN_LIST _lm_linear_routes)
        message(FATAL_ERROR "INFINIOPS_LM_DIRECT_${route} requires the NVIDIA LM recipe")
      endif()
      foreach(_unit IN ITEMS ${ARGN})
        list(APPEND _lm_replaced_nvidia_native_sources
          "${_fixed_source_view}/src/native/cuda/nvidia/${_unit}")
      endforeach()
    endif()
    list(APPEND _profile_platform_packages "${package}")
    list(APPEND _lm_direct_routes "${route}")
    set(_lm_direct_package_${route} "${package}")
    set(_lm_direct_adapter_${route} "${adapter}")
  endif()
endmacro()

infiniops_lm_direct_route(CPU_SILU cpu/native/silu_and_mul silu_and_mul "CPU packed SiLU")
infiniops_lm_direct_route(CPU_ROW_L2 cpu/native/row_l2_normalize row_l2_normalize "CPU row L2 normalization")
infiniops_lm_direct_route(CPU_CAST cpu/native/cast cast "CPU Cast")
infiniops_lm_direct_route(CPU_FILL cpu/native/fill fill "CPU scalar Fill")
infiniops_lm_direct_route(CPU_MUL cpu/native/mul mul "CPU tensor and scalar Mul")
infiniops_lm_direct_route(CPU_ADD cpu/native/add add "CPU alpha-scaled Add")
infiniops_lm_direct_route(CPU_RELU cpu/native/relu relu "CPU ReLU")
infiniops_lm_direct_route(CPU_UNARY_SILU cpu/native/silu silu "CPU unary SiLU")
infiniops_lm_direct_route(CPU_CAT cpu/native/cat cat "CPU Cat")
infiniops_lm_direct_route(CPU_EMBEDDING cpu/native/embedding embedding "CPU Embedding")
infiniops_lm_direct_route(CPU_RMS_NORM cpu/native/rms_norm rms_norm "CPU RMSNorm")
infiniops_lm_direct_route(CPU_SEPARATE_TABLE_ROPE cpu/native/separate_table_rope
  separate_table_rope "CPU separate-table RoPE")
infiniops_lm_direct_route(CPU_GEMM cpu/native/gemm gemm "CPU GEMM")
infiniops_lm_direct_route(NVIDIA_SILU nvidia/cuda/silu_and_mul silu_and_mul "modern CUDA packed SiLU")
infiniops_lm_direct_route(NVIDIA_ADD nvidia/cuda/add add "modern CUDA Add")
infiniops_lm_direct_route(NVIDIA_GEMM nvidia/cublas/gemm gemm "cuBLAS GEMM")
infiniops_lm_direct_route(NVIDIA_COPY nvidia/cuda/copy copy "CUDA Copy")
infiniops_lm_direct_route(NVIDIA_ROTARY nvidia/cuda/rotary_embedding rotary_embedding "CUDA packed rotary")
infiniops_lm_direct_route(NVIDIA_EMBEDDING nvidia/cuda/embedding embedding "CUDA Embedding")
infiniops_lm_direct_route(NVIDIA_FILL nvidia/cuda/fill fill "CUDA scalar Fill")
infiniops_lm_direct_route(NVIDIA_CAST nvidia/cuda/cast cast "CUDA Cast")
infiniops_lm_direct_route(NVIDIA_ARGMAX nvidia/cuda/argmax argmax "CUDA Argmax")
infiniops_lm_direct_route(NVIDIA_UNARY_SILU nvidia/cuda/silu silu "CUDA unary SiLU")
infiniops_lm_direct_route(NVIDIA_SIGMOID nvidia/cuda/sigmoid sigmoid "CUDA Sigmoid")
infiniops_lm_direct_route(NVIDIA_GELU nvidia/cuda/gelu gelu "CUDA GELU")
infiniops_lm_direct_route(NVIDIA_SOFTMAX nvidia/cuda/softmax softmax "CUDA Softmax")
infiniops_lm_direct_route(NVIDIA_LAYER_NORM nvidia/cuda/layer_norm layer_norm "CUDA LayerNorm"
  ops/layer_norm/kernel.cu)
infiniops_lm_direct_route(NVIDIA_FUSED_ADD_RMS_NORM nvidia/cuda/fused_add_rms_norm fused_add_rms_norm "CUDA fused residual RMS")
infiniops_lm_direct_route(NVIDIA_MUL nvidia/cuda/mul mul "CUDA tensor and scalar Mul"
  ops/mul/scalar.cu)
infiniops_lm_direct_route(NVIDIA_QUICK_GELU nvidia/cuda/quick_gelu quick_gelu "CUDA QuickGelu"
  ops/quick_gelu/kernel.cu)
infiniops_lm_direct_route(NVIDIA_RELU nvidia/cuda/relu relu "CUDA ReLU")
infiniops_lm_direct_route(NVIDIA_CAT nvidia/cuda/cat cat "CUDA Cat with typed Copy children"
  ops/cat/kernel.cu)
infiniops_lm_direct_route(NVIDIA_MROPE nvidia/cuda/mrope mrope "CUDA multimodal rotary embeddings")
infiniops_lm_direct_route(NVIDIA_SEPARATE_TABLE_ROPE nvidia/cuda/separate_table_rope
  separate_table_rope "CUDA separate-table rotary embeddings")
infiniops_lm_direct_route(NVIDIA_SUM nvidia/cuda/sum sum "CUDA Sum"
  ops/sum/kernel.cu)
infiniops_lm_direct_route(NVIDIA_TAKE nvidia/cuda/take take "CUDA Take"
  ops/take/kernel.cu)
infiniops_lm_direct_route(NVIDIA_TRIANGULAR nvidia/cuda/triangular "tril;triu"
  "CUDA triangular masks")
infiniops_lm_direct_route(NVIDIA_PAD nvidia/cuda/pad pad "CUDA constant Pad"
  ops/pad/kernel.cu)
infiniops_lm_direct_route(NVIDIA_PER_TENSOR_I8 nvidia/cuda/per_tensor_i8
  "per_tensor_quant_i8;per_tensor_dequant_i8" "CUDA per-tensor INT8 conversion"
  ops/per_tensor_i8/kernel.cu)
infiniops_lm_direct_route(NVIDIA_PER_CHANNEL_I8 nvidia/cuda/per_channel_quant_i8
  per_channel_quant_i8 "CUDA per-channel INT8 quantization"
  ops/per_channel_quant_i8/kernel.cu)
infiniops_lm_direct_route(NVIDIA_I8_GEMM nvidia/cublas/i8_gemm i8_gemm
  "cuBLAS INT8 GEMM with CUDA epilogue" ops/i8_gemm/kernel.cu)
infiniops_lm_direct_route(NVIDIA_KV_WRITE nvidia/cuda/reshape_and_cache_flash
  reshape_and_cache_flash "CUDA paged KV cache write")
infiniops_lm_direct_route(NVIDIA_MOE_ALIGNMENT nvidia/cuda/moe_align_block_size
  moe_align_block_size "CUDA MoE token alignment" ops/moe_align_block_size/kernel.cu)
infiniops_lm_direct_route(NVIDIA_MOE_TOPK nvidia/cuda/moe_topk "topk_softmax;topk_sigmoid"
  "CUDA MoE top-k routing" ops/topk_softmax/kernel.cu ops/topk_sigmoid/kernel.cu)
infiniops_lm_direct_route(NVIDIA_MOE_FUSED_GATE nvidia/cuda/moe_fused_gate
  moe_fused_gate "CUDA grouped MoE gate" ops/moe_fused_gate/kernel.cu)
infiniops_lm_direct_route(NVIDIA_MOE_FUSED_DENSE nvidia/cutlass/moe_fused_dense
  moe_fused_dense "CUTLASS grouped MoE expert compute" ops/moe_fused_dense/kernel.cu)
infiniops_lm_direct_route(NVIDIA_DEEPSEEK_MOE nvidia/cublas/deepseek_moe
  deepseek_moe "cuBLAS separate-expert MoE" ops/deepseek_moe/kernel.cu)
infiniops_lm_direct_route(NVIDIA_DELTA_GATING nvidia/cuda/fused_gated_delta_net_gating
  fused_gated_delta_net_gating "CUDA fused Gated Delta gating")
infiniops_lm_direct_route(NVIDIA_CAUSAL_CONV nvidia/cuda/causal_conv1d
  causal_conv1d "CUDA causal convolution with indexed state")
infiniops_lm_direct_route(NVIDIA_RECURRENT_DELTA nvidia/cuda/recurrent_gated_delta_rule
  recurrent_gated_delta_rule "CUDA recurrent gated delta with indexed state")
infiniops_lm_direct_route(NVIDIA_CHUNK_DELTA nvidia/cuda/chunk_gated_delta_rule
  chunk_gated_delta_rule "CUDA chunk gated delta with indexed state")
infiniops_lm_direct_route(NVIDIA_MAMBA_SCAN nvidia/cuda/mamba_selective_scan
  mamba_selective_scan "CUDA Mamba selective scan with FP32 state")
infiniops_lm_direct_route(NVIDIA_RESIZE_BILINEAR nvidia/cuda/resize_bilinear2d
  upsample_bilinear2d "CUDA NCHW bilinear resize" ops/upsample_bilinear2d/kernel.cu)
infiniops_lm_direct_route(NVIDIA_CONVOLUTION nvidia/cuda/convolution
  convolution "CUDA grouped convolution with persistent device metadata")
infiniops_lm_direct_route(NVIDIA_RMS_NORM nvidia/cuda/rms_norm rms_norm "CUDA RMS normalization")
infiniops_lm_direct_route(NVIDIA_SAMPLING nvidia/flashinfer/top_k_top_p_sampling_from_logits
  top_k_top_p_sampling_from_logits@16 "FlashInfer top-k/top-p sampling")
infiniops_lm_direct_route(NVIDIA_FLASHATTENTION nvidia/flashattention/attention
  "flash_attn_varlen_func;flash_attn_with_kvcache" "FlashAttention varlen and KV inference")
infiniops_lm_direct_route(NVIDIA_W4_MARLIN nvidia/marlin/w4a16
  "w4_marlin_parameters;w4_marlin_repack;w4_marlin_gemm" "Marlin AWQ and GPTQ W4A16")

# Only this profile owns the compile policy of the fixed adapters. An
# implementation selected by another consumer keeps its normal build flags.
set(_lm_definitions_cpu_rms_norm "INFINIOPS_CPU_RMS_NORM_FUSED=$<BOOL:${INFINIOPS_LM_FUSED_RMS}>")
set(_lm_definitions_nvidia_rms_norm "INFINIOPS_NVIDIA_RMS_NORM_FUSED=$<BOOL:${INFINIOPS_LM_FUSED_RMS}>")
set(_lm_includes_nvidia_copy "${PROJECT_SOURCE_DIR}/providers")
set(_lm_definitions_nvidia_copy
  "INFINIOPS_NVIDIA_COPY_FUSED_GRAPH=$<BOOL:${INFINIOPS_LM_FUSED_GRAPH_OBJECTS}>"
  "INFINIOPS_NVIDIA_COPY_SHARED_METADATA=$<BOOL:${INFINIOPS_LM_SHARED_COPY_METADATA}>")
if(INFINIOPS_LM_FUSED_GRAPH_OBJECTS)
  set(_lm_definitions_nvidia_flash_attn_with_kvcache INFINIOPS_LEGACY_NVIDIA_KV_ATTENTION_FUSED=1)
  set(_lm_definitions_nvidia_silu_and_mul INFINIOPS_LEGACY_NVIDIA_SILU_FUSED=1)
  foreach(_route GEMM ROTARY EMBEDDING FUSED_ADD_RMS_NORM)
    if(INFINIOPS_LM_DIRECT_NVIDIA_${_route})
      set(_op "${_lm_direct_adapter_NVIDIA_${_route}}")
      set(_lm_definitions_nvidia_${_op} INFINIOPS_NVIDIA_${_route}_FUSED_GRAPH=1)
    endif()
  endforeach()
endif()
# The original recipe promises host replay for these two adapters. Only
# the extended recipe opts into their device-graph qualification.
if(INFINIOPS_LEGACY_ADDITIONS AND INFINIOPS_LM_EXTENDED_PROVIDERS AND INFINIOPS_ENABLE_NVIDIA)
  foreach(_route IN ITEMS NVIDIA_MROPE NVIDIA_RECURRENT_DELTA)
    if(INFINIOPS_LM_DIRECT_${_route})
      set(_op "${_lm_direct_adapter_${_route}}")
      list(APPEND _lm_definitions_nvidia_${_op} INFINIOPS_EXTENDED_DEVICE_CAPTURE=1)
    endif()
  endforeach()
endif()
set(_lm_storage_args)
if(INFINIOPS_LM_DIRECT_NVIDIA_KV_WRITE)
  # The replacement is capture-safe but deliberately has no fused Make factory.
  list(APPEND _lm_storage_args --object-only-route nvidia.reshape_and_cache_flash.0)
endif()
if(INFINIOPS_LM_DIRECT_NVIDIA_CONVOLUTION)
  list(APPEND _profile_lock_inputs "${PROJECT_SOURCE_DIR}/legacy/providers/nvidia/convolution.h")
endif()
if(INFINIOPS_ENABLE_NVIDIA AND NOT INFINIOPS_LM_DIRECT_NVIDIA_COPY)
  set_source_files_properties("${PROJECT_BINARY_DIR}/generated/lm-native/register_lm_native_nvidia_copy_0.cu" PROPERTIES
    INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/providers"
    COMPILE_DEFINITIONS "INFINIOPS_NVIDIA_COPY_SHARED_METADATA=$<BOOL:${INFINIOPS_LM_SHARED_COPY_METADATA}>")
endif()

if(INFINIOPS_ENABLE_NVIDIA OR INFINIOPS_LM_NVIDIA_LINEAR)
  set(_profile_cuda_runtime nvidia)
  # Keep language initialization in the directory that compiles the NVCC bridge.
  enable_language(CUDA)
  find_package(CUDAToolkit 12.3 REQUIRED)
endif()
include("${PROJECT_SOURCE_DIR}/legacy/cmake/LmCompatibility.cmake")

set(INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "INFINIOPS_INTERNAL void register_lm_native_providers(Registry &);")
set(INFINIOPS_PROFILE_REGISTRATION_CALL "    register_lm_native_providers(*result);")

include("${PROJECT_SOURCE_DIR}/legacy/lm/adapters/attention/PagedAttention.cmake")

# Account for extensions separately from the immutable upstream inventory.
file(GLOB _extension_specs CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/legacy/lm/extensions/*.json")
list(APPEND _profile_lock_inputs ${_extension_specs}
  "${PROJECT_SOURCE_DIR}/legacy/tools/generate_compat.py"
  "${PROJECT_SOURCE_DIR}/legacy/tools/cache_schema.json"
  "${PROJECT_SOURCE_DIR}/providers/common/cuda_style/causal_conv1d/domain.h"
  "${PROJECT_SOURCE_DIR}/legacy/lm/adapters/sequence_state/qualification.h")
if(INFINIOPS_ENABLE_NVIDIA)
  list(APPEND _profile_lock_inputs
    "${PROJECT_SOURCE_DIR}/legacy/providers/nvidia/sequence_extensions.cu"
    "${PROJECT_SOURCE_DIR}/providers/nvidia/cuda/plan_metadata.h"
    "${PROJECT_SOURCE_DIR}/providers/nvidia/cuda/causal_conv1d/submission.h"
    "${PROJECT_SOURCE_DIR}/providers/nvidia/cuda/causal_conv1d/activated.cuh"
    "${PROJECT_SOURCE_DIR}/providers/nvidia/cuda/recurrent_gated_delta_rule/packed.cuh"
    "${PROJECT_SOURCE_DIR}/providers/common/cuda_style/causal_conv1d/activated.cuh"
    "${PROJECT_SOURCE_DIR}/providers/common/cuda_style/recurrent_gated_delta_rule/packed.cuh")
  string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
    "\nINFINIOPS_INTERNAL void register_sequence_extensions(Registry &);")
  string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
    "\n    register_sequence_extensions(*result);")
endif()

function(infiniops_attach_lm_profile product builtin_providers)
  infiniops_attach_lm_compat(${product})
  if(INFINIOPS_LM_PAGED_ATTENTION)
    infiniops_attach_paged_attention(${product})
  endif()
  foreach(_route IN LISTS _lm_direct_routes)
    string(REPLACE "/" "_" _package_name "${_lm_direct_package_${_route}}")
    target_compile_definitions(infiniops_package_${_package_name} PRIVATE
      INFINIOPS_${_route}_FROZEN_PROFILE=1)
  endforeach()
  if(INFINIOPS_LM_DIRECT_NVIDIA_COPY)
    target_compile_definitions(infiniops_package_nvidia_cuda_copy PRIVATE
      INFINIOPS_NVIDIA_COPY_SHARED_METADATA=$<BOOL:${INFINIOPS_LM_SHARED_COPY_METADATA}>)
  endif()
  if(_builtin_numeric_add)
    target_link_libraries(infiniops_package_cpu_native_add PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(TARGET ${builtin_providers})
    target_include_directories(${builtin_providers} SYSTEM BEFORE PRIVATE "${INFINIOPS_LM_COMPAT_INCLUDE}")
    target_compile_definitions(${builtin_providers} PRIVATE WITH_CPU=1)
    if(INFINIOPS_ENABLE_NVIDIA)
      target_compile_definitions(${builtin_providers} PRIVATE WITH_NVIDIA=1)
    endif()
    # Match the original frontend flags on the built-in CPU provider units.
    target_link_libraries(${builtin_providers} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endfunction()
