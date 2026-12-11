if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA CUTLASS MoE requires the NVIDIA InfiniRT SDK")
endif()

# The frozen SM80 build compiles this kernel with CUTLASS 3.5.1 from the
# toolchain's include search. FlashAttention owns a separate CUTLASS revision.
find_path(INFINIOPS_NVIDIA_MOE_CUTLASS_INCLUDE_DIR
  NAMES cutlass/gemm/device/gemm_grouped.h
  DOC "CUTLASS include directory for NVIDIA grouped MoE, 3.5.1 on the fixed A100 recipe")
if(NOT EXISTS "${INFINIOPS_NVIDIA_MOE_CUTLASS_INCLUDE_DIR}/cutlass/gemm/device/gemm_grouped.h")
  message(FATAL_ERROR "Select the grouped MoE CUTLASS headers with INFINIOPS_NVIDIA_MOE_CUTLASS_INCLUDE_DIR")
endif()

infiniops_add_provider_package(NAME nvidia_cutlass_moe_fused_dense ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS moe/moe_fused_dense
  SOURCES moe_fused_dense.cc submission.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${INFINIOPS_NVIDIA_MOE_CUTLASS_INCLUDE_DIR}"
  LINK_LIBRARIES CUDA::cudart)
install(FILES "${CMAKE_CURRENT_LIST_DIR}/LICENSES/InfiniCore-MIT.txt"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps")
