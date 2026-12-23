find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(NINE_AOT_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH "Build-only NineToothed environment")
set(NINE_AOT_QK_WIDTHS "" CACHE STRING "Requested per-head widths")
if(NOT NINE_AOT_QK_WIDTHS OR NOT "${CMAKE_CUDA_ARCHITECTURES}" MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "NineToothed QK needs NINE_AOT_QK_WIDTHS and one numeric CUDA architecture")
endif()
set(_qk_dir "${CMAKE_CURRENT_BINARY_DIR}/nine-qk")
set(_qk_stamp "${_qk_dir}/image-inputs.txt")
file(CONFIGURE OUTPUT "${_qk_stamp}"
  CONTENT "@NINE_AOT_PYTHON@|@CMAKE_CUDA_ARCHITECTURES@|@NINE_AOT_QK_WIDTHS@\n" @ONLY)
add_custom_command(OUTPUT "${_qk_dir}/qk_images.h"
  COMMAND "${NINE_AOT_PYTHON}" -B "${CMAKE_CURRENT_LIST_DIR}/generate.py"
          "${_qk_dir}" "${CMAKE_CUDA_ARCHITECTURES}" ${NINE_AOT_QK_WIDTHS}
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/generate.py" "${_qk_stamp}"
  BYPRODUCTS "${_qk_dir}/manifest.json" VERBATIM)
infiniops_add_provider_package(NAME external_nine_qk ROOT "${CMAKE_CURRENT_LIST_DIR}"
  LANGUAGES CXX CUDA_RUNTIME nvidia INCLUDE_DIRS "${_qk_dir}" LINK_LIBRARIES CUDA::cuda_driver
  SOURCES qk.cc REQUIRES_CONTRACTS normalization/fused_qk_norm normalization/fused_qk_rms_norm
  PRIVATE_HEADERS ../external_triton_rms/providers/cuda_aot.h generate.py)
target_sources(infiniops_package_external_nine_qk PRIVATE "${_qk_dir}/qk_images.h")
if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_external_nine_qk APPEND PROPERTY INFINIOPS_TUNING_IDS
    external.nvidia.fused_qk_norm.ninetoothed_aot external.nvidia.fused_qk_rms_norm.ninetoothed_aot)
endif()
