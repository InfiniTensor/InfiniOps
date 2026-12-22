find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(CUDAToolkit 12.9 REQUIRED)
set(TRITON_AOT_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH "Python with the pinned build-only Triton")
set(_aot_dir "${CMAKE_CURRENT_BINARY_DIR}/external-triton-rms")
file(GLOB _aot_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*_aot.py")
set(_aot_headers)
foreach(_aot_source IN LISTS _aot_sources)
  get_filename_component(_stem "${_aot_source}" NAME_WE)
  string(REGEX REPLACE "_aot$" "" _name "${_stem}")
  set(_header "${_aot_dir}/${_name}_bundle.h")
  list(APPEND _aot_headers "${_header}")
  add_custom_command(
    OUTPUT "${_header}"
    BYPRODUCTS "${_aot_dir}/${_name}-build.json"
    COMMAND "${TRITON_AOT_PYTHON}" -B "${_aot_source}" --output "${_aot_dir}"
    DEPENDS "${_aot_source}" "${CMAKE_CURRENT_LIST_DIR}/requirements-linux-py312.txt"
    VERBATIM)
endforeach()
infiniops_add_provider_package(NAME external_triton_rms
  ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm sequence/recurrent_gated_delta_rule
  LANGUAGES CXX CUDA_RUNTIME nvidia
  INCLUDE_DIRS "${_aot_dir}" LINK_LIBRARIES CUDA::cuda_driver
  PRIVATE_HEADERS providers/cuda_aot.h recurrent_delta_aot.py rms_norm_aot.py
                  requirements-linux-py312.txt)
target_sources(infiniops_package_external_triton_rms PRIVATE ${_aot_headers})
if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_external_triton_rms APPEND PROPERTY
    INFINIOPS_TUNING_IDS "external.nvidia.rms_norm.triton_aot")
  set_property(TARGET infiniops_package_external_triton_rms APPEND PROPERTY
    INFINIOPS_TUNING_IDS "external.nvidia.recurrent_gated_delta_rule.triton_aot")
endif()
