# DTK CUDA compatibility libraries do not export hipStreamGetDevice.
# Resolve the native HIP runtime from the same toolchain.
get_filename_component(_hygon_dtk_root "${HYGON_DTK_CUDA_ROOT}/../.." REALPATH)
find_library(_hygon_dtk_hip_runtime NAMES amdhip64 galaxyhip
  PATHS "${_hygon_dtk_root}/lib" "${_hygon_dtk_root}/lib64" "${_hygon_dtk_root}/hip/lib"
  NO_DEFAULT_PATH REQUIRED)
