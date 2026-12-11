include_guard(GLOBAL)

function(infiniops_verify_hygon_linked_torch_abi torch_root sdk_abi)
  if(NOT sdk_abi MATCHES "^[01]$")
    message(FATAL_ERROR "Hygon linked Torch requires an explicit InfiniOps SDK libstdc++ ABI.")
  endif()
  # Existing ABI 0 release recipes already lock their Torch installation.
  if(NOT HYGON_LINKED_TORCH_PYTHON AND sdk_abi STREQUAL "0")
    return()
  endif()
  if(NOT IS_ABSOLUTE "${HYGON_LINKED_TORCH_PYTHON}" OR
      NOT EXISTS "${HYGON_LINKED_TORCH_PYTHON}" OR IS_DIRECTORY "${HYGON_LINKED_TORCH_PYTHON}")
    message(FATAL_ERROR "Set HYGON_LINKED_TORCH_PYTHON to the absolute interpreter path for the frozen Torch installation.")
  endif()
  string(SHA256 _identity "${torch_root}\n${HYGON_LINKED_TORCH_PYTHON}\n${sdk_abi}")
  get_property(_verified GLOBAL PROPERTY "INFINIOPS_HYGON_TORCH_ABI_${_identity}")
  if(_verified)
    return()
  endif()
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "CUDA_VISIBLE_DEVICES=" "HIP_VISIBLE_DEVICES="
      "ROCR_VISIBLE_DEVICES=" "OMP_NUM_THREADS=1"
      "${HYGON_LINKED_TORCH_PYTHON}" -I -B -c [=[
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve(strict=True)
sys.path.insert(0, str(root.parent))
import torch

if Path(torch.__file__).resolve().parent != root:
    raise RuntimeError("Imported Torch is outside the frozen installation")
print(int(torch.compiled_with_cxx11_abi()))
]=] "${torch_root}"
    OUTPUT_VARIABLE _torch_abi OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE _torch_error RESULT_VARIABLE _result TIMEOUT 30)
  if(NOT _result STREQUAL "0" OR NOT _torch_abi MATCHES "^[01]$")
    message(FATAL_ERROR "Could not verify the frozen Hygon Torch libstdc++ ABI: ${_torch_error}")
  endif()
  if(NOT _torch_abi STREQUAL sdk_abi)
    message(FATAL_ERROR "Hygon Torch libstdc++ ABI ${_torch_abi} differs from InfiniOps SDK ABI ${sdk_abi}.")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${HYGON_LINKED_TORCH_PYTHON}" "${torch_root}/__init__.py")
  set_property(GLOBAL PROPERTY "INFINIOPS_HYGON_TORCH_ABI_${_identity}" TRUE)
endfunction()

function(infiniops_verify_hygon_linked_dependencies torch_root hip_include cuda_root lock torch_libraries)
  # DTK 26.04 ships its CUDA compatibility toolkit under cuda/ and HIP under hip/.
  # Compare the resolved HIP include tree so the top-level DTK alias also works.
  get_filename_component(_cuda_root "${cuda_root}" REALPATH)
  get_filename_component(_dtk_root "${_cuda_root}/../.." REALPATH)
  get_filename_component(_selected_include "${hip_include}" REALPATH)
  get_filename_component(_selected_hip "${_selected_include}/hip" REALPATH)
  set(_dtk_hip "${_dtk_root}/hip/include/hip")
  if(NOT IS_ABSOLUTE "${hip_include}" OR NOT IS_DIRECTORY "${_dtk_hip}"
      OR (NOT "${_selected_include}" STREQUAL "${_dtk_root}/hip/include"
          AND NOT "${_selected_include}" STREQUAL "${_dtk_root}/include")
      OR NOT "${_selected_hip}" STREQUAL "${_dtk_hip}")
    message(FATAL_ERROR "Select the HIP include tree from the same DTK installation as HYGON_DTK_CUDA_ROOT.")
  endif()
  if(NOT IS_ABSOLUTE "${torch_root}")
    message(FATAL_ERROR "HYGON_LINKED_TORCH_ROOT must be an absolute path to the frozen Torch installation.")
  endif()
  if(NOT IS_ABSOLUTE "${lock}" OR NOT EXISTS "${lock}" OR IS_DIRECTORY "${lock}")
    message(FATAL_ERROR "Set HYGON_LINKED_DEPENDENCY_LOCK to the frozen Torch and DTK HIP SHA-256 manifest.")
  endif()
  set(_torch_inputs include/c10/hip/HIPStream.h)
  set(_libraries)
  foreach(_name IN ITEMS torch torch_cpu c10 torch_hip c10_hip)
    set(_library "lib/lib${_name}.so")
    list(APPEND _torch_inputs "${_library}")
    list(APPEND _libraries "${torch_root}/${_library}")
  endforeach()

  file(STRINGS "${lock}" _locked_files ENCODING UTF-8)
  set(_dependencies "${lock}")
  foreach(_name IN ITEMS ${_torch_inputs} hip/hip_runtime_api.h)
    if(_name STREQUAL "hip/hip_runtime_api.h")
      set(_file "${hip_include}/${_name}")
    else()
      set(_file "${torch_root}/${_name}")
    endif()
    if(NOT EXISTS "${_file}" OR IS_DIRECTORY "${_file}")
      message(FATAL_ERROR "Missing fixed Hygon linked dependency: ${_file}")
    endif()
    file(SHA256 "${_file}" _sha256)
    set(_entry "${_sha256}  ${_name}")
    list(FIND _locked_files "${_entry}" _index)
    if(_index LESS 0)
      message(FATAL_ERROR "Hygon linked dependency differs from the frozen manifest: ${_name}")
    endif()
    list(REMOVE_AT _locked_files ${_index})
    # Ninja normalizes lexical aliases in regeneration rules. Deduplicate them
    # before generation while retaining a separate watch for a real symlink.
    get_filename_component(_watched_file "${_file}" ABSOLUTE)
    get_filename_component(_real_file "${_file}" REALPATH)
    list(APPEND _dependencies "${_watched_file}" "${_real_file}")
  endforeach()
  if(_locked_files)
    message(FATAL_ERROR "Unexpected entries in the Hygon linked dependency manifest.")
  endif()
  list(REMOVE_DUPLICATES _dependencies)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_dependencies})
  set(${torch_libraries} "${_libraries}" PARENT_SCOPE)
endfunction()
