find_package(CUDAToolkit 12.9 REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(NINE_VARIANT_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH "NineToothed build interpreter")
set(NINE_VARIANT_LOCK "" CACHE STRING "Reviewed SHA256 of the variant manifest")
set(NINE_AOT_WIDTHS "" CACHE STRING "RMSNorm row specializations")
if(NOT "${CMAKE_CUDA_ARCHITECTURES}" MATCHES "^[1-9][0-9]*$" OR NOT NINE_AOT_WIDTHS)
  message(FATAL_ERROR "NineToothed variants need one numeric SM and NINE_AOT_WIDTHS")
endif()
string(LENGTH "${NINE_VARIANT_LOCK}" _size)
if((INFINIOPS_ENABLE_TUNING OR NOT "${NINE_VARIANT_LOCK}" STREQUAL "") AND
   (NOT _size EQUAL 64 OR NOT NINE_VARIANT_LOCK MATCHES "^[0-9a-f]+$"))
  message(FATAL_ERROR "Build without tuning first, then pin its manifest with NINE_VARIANT_LOCK")
endif()

set(_nv_root "${CMAKE_CURRENT_LIST_DIR}")
set(_nv_out "${CMAKE_CURRENT_BINARY_DIR}/nine-variants")
set(_nv_widths ${NINE_AOT_WIDTHS})
foreach(_width IN LISTS _nv_widths)
  if(NOT _width MATCHES "^[1-9][0-9]*$" OR _width GREATER 65536)
    message(FATAL_ERROR "Invalid RMSNorm row width")
  endif()
  math(EXPR _tail "${_width} & (${_width} - 1)")
  if(_tail)
    message(FATAL_ERROR "NineToothed requires power-of-two widths")
  endif()
endforeach()
list(REMOVE_DUPLICATES _nv_widths)
list(SORT _nv_widths COMPARE NATURAL)
file(GLOB _nv_files CONFIGURE_DEPENDS RELATIVE "${_nv_root}"
     "${_nv_root}/normalization/rms_norm/*.py")
if(NOT _nv_files)
  message(FATAL_ERROR "No RMSNorm variants")
endif()
set(_nv_tools compile.py verify.py register.cc.in provider-package.cmake variant.h
  ../generate.py ../providers/row.h ../../external_triton_rms/providers/cuda_aot.h)
set(_nv_depends)
foreach(_file IN LISTS _nv_tools _nv_files)
  get_filename_component(_path "${_nv_root}/${_file}" ABSOLUTE)
  list(APPEND _nv_depends "${_path}")
endforeach()

# Each translation unit exists before registration discovery. Its source lock
# binds normalized build options and, for tuning, the exact reviewed images.
set(_nv_units)
set(_nv_ids)
set(_nv_stamp "${_nv_out}/inputs.txt")
set(inputs "sm=${CMAKE_CUDA_ARCHITECTURES} widths=${_nv_widths} manifest=${NINE_VARIANT_LOCK}")
file(CONFIGURE OUTPUT "${_nv_stamp}" CONTENT "@inputs@\n@_nv_files@\n" @ONLY)
foreach(_file IN LISTS _nv_files)
  if(NOT _file MATCHES "^normalization/rms_norm/([a-z][a-z0-9_]*)[.]py$")
    message(FATAL_ERROR "Invalid RMSNorm variant path: ${_file}")
  endif()
  set(entry "nine_variant_${CMAKE_MATCH_1}")
  file(STRINGS "${_nv_root}/${_file}" _warps LIMIT_COUNT 1)
  if(NOT _warps MATCHES "^WARPS = (1|2|4|8)$")
    message(FATAL_ERROR "Expected a static WARPS declaration in ${_file}")
  endif()
  set(id "external.nvidia.rms_norm.${entry}")
  list(APPEND _nv_ids "${id}")
  set(_unit "${_nv_out}/${entry}.cc")
  configure_file("${_nv_root}/register.cc.in" "${_unit}" @ONLY)
  list(APPEND _nv_units "${_unit}")
endforeach()

set(_nv_header "${_nv_out}/nine_bundle.h")
add_custom_command(OUTPUT "${_nv_header}"
  BYPRODUCTS "${_nv_out}/manifest.json"
  COMMAND "${NINE_VARIANT_PYTHON}" -B "${_nv_root}/compile.py" "${_nv_out}"
          "${CMAKE_CUDA_ARCHITECTURES}" "${NINE_VARIANT_LOCK}" ${_nv_widths} --files ${_nv_files}
  DEPENDS ${_nv_depends} "${_nv_stamp}"
  VERBATIM)
infiniops_add_provider_package(NAME external_nine_variants
  ROOT "${_nv_root}" LANGUAGES CXX CUDA_RUNTIME nvidia
  INCLUDE_DIRS "${_nv_out}" LINK_LIBRARIES CUDA::cuda_driver
  SOURCES ${_nv_units} REQUIRES_CONTRACTS normalization/rms_norm
  PRIVATE_HEADERS ${_nv_tools} ${_nv_files})
set(_nv_target infiniops_package_external_nine_variants)
target_sources(${_nv_target} PRIVATE "${_nv_header}")
if(NOT "${NINE_VARIANT_LOCK}" STREQUAL "")
  # Check every locked build, even if Ninja sees no change in the inputs
  # to the generator or the bundle has been replaced with an older file.
  add_custom_target(infiniops_verify_nine_bundle
    COMMAND "${Python3_EXECUTABLE}" -ISB "${_nv_root}/verify.py"
            "${_nv_header}" "${_nv_out}/manifest.json" "${NINE_VARIANT_LOCK}"
    DEPENDS "${_nv_header}" "${_nv_root}/verify.py"
    VERBATIM)
  add_dependencies(${_nv_target} infiniops_verify_nine_bundle)
endif()
foreach(_unit IN LISTS _nv_units)
  infiniops_mark_implementation(${_nv_target} "${_unit}" normalization/rms_norm nvidia)
endforeach()
if(INFINIOPS_ENABLE_TUNING AND NINE_VARIANT_LOCK)
  # Review every image in this manifest before pinning it. Only an exact
  # offline decision can select a variant. Never advertise plan recycling.
  set_property(TARGET ${_nv_target} APPEND PROPERTY INFINIOPS_TUNING_IDS "${_nv_ids}")
endif()
