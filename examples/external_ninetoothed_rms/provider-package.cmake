find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(NINE_AOT_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH "Build-only NineToothed environment")
set(NINE_AOT_WIDTHS "" CACHE STRING "Specializations requested by the workload")
if(NOT NINE_AOT_WIDTHS)
  message(FATAL_ERROR "Supply NINE_AOT_WIDTHS from the offline workload")
endif()
option(NINE_AOT_RESIDUAL "Build the in-place residual normalization image too" OFF)
set(_nine_sources providers/norm.cc)
set(_nine_contracts normalization/rms_norm)
set(_nine_args)
if(NINE_AOT_RESIDUAL)
  list(APPEND _nine_sources providers/residual.cc)
  list(APPEND _nine_contracts normalization/fused_add_rms_norm)
  list(APPEND _nine_args --residual)
endif()
if(NOT "${CMAKE_CUDA_ARCHITECTURES}" MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "NineToothed AOT requires one explicit numeric CUDA architecture")
endif()
set(_nine_dir "${CMAKE_CURRENT_BINARY_DIR}/nine-rms")
set(_nine_stamp "${_nine_dir}/image-inputs.txt")
file(CONFIGURE OUTPUT "${_nine_stamp}"
  CONTENT "@NINE_AOT_PYTHON@|@CMAKE_CUDA_ARCHITECTURES@|@NINE_AOT_WIDTHS@|@NINE_AOT_RESIDUAL@\n"
  @ONLY)
set(_nine_header "${_nine_dir}/nine_bundle.h")
add_custom_command(OUTPUT "${_nine_header}"
  COMMAND "${NINE_AOT_PYTHON}" -B "${CMAKE_CURRENT_LIST_DIR}/generate.py"
          "${_nine_dir}" ${NINE_AOT_WIDTHS} --arch "${CMAKE_CUDA_ARCHITECTURES}" ${_nine_args}
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/generate.py" "${_nine_stamp}"
  BYPRODUCTS "${_nine_dir}/manifest.json"
  VERBATIM)
infiniops_add_provider_package(NAME external_nine_rms
  ROOT "${CMAKE_CURRENT_LIST_DIR}" LANGUAGES CXX CUDA_RUNTIME nvidia
  INCLUDE_DIRS "${_nine_dir}" LINK_LIBRARIES CUDA::cuda_driver
  SOURCES ${_nine_sources} REQUIRES_CONTRACTS ${_nine_contracts}
  PRIVATE_HEADERS providers/row.h ../external_triton_rms/providers/cuda_aot.h generate.py)
target_sources(infiniops_package_external_nine_rms PRIVATE "${_nine_header}")
if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_external_nine_rms APPEND PROPERTY
    INFINIOPS_TUNING_IDS "external.nvidia.rms_norm.ninetoothed_aot")
  if(NINE_AOT_RESIDUAL)
    set_property(TARGET infiniops_package_external_nine_rms APPEND PROPERTY
      INFINIOPS_TUNING_IDS "external.nvidia.fused_add_rms_norm.ninetoothed_aot")
  endif()
endif()
