# Preload for the InfiniTrain add_subdirectory consumer. The parent supplies
# the installed RT prefix and CUDA toolkit. No product detection in core.
set(INFINIOPS_ENABLE_TRAIN_COMPAT ON CACHE BOOL "")
set(INFINIOPS_ENABLE_LEGACY ON CACHE BOOL "")
set(INFINIOPS_ENABLE_BUILTIN_CPU OFF CACHE BOOL "")
set(INFINIOPS_ENABLE_LM_COMPAT OFF CACHE BOOL "")
set(INFINIOPS_PLATFORM_PACKAGES "nvidia/cuda/add;nvidia/cublas/gemm" CACHE STRING "")
set(INFINIOPS_DISCOVER_PLATFORM nvidia CACHE STRING "")
set(INFINIOPS_ALL_CONTRACTS ON CACHE BOOL "")
set(BUILD_TESTING OFF CACHE BOOL "")
