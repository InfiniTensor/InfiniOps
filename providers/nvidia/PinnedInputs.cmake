include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../common/cuda_style/PinnedInputs.cmake")

function(infiniops_nvidia_stage_kernel_inputs root manifest destination operation)
  if(root STREQUAL "")
    get_filename_component(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../lm_native" ABSOLUTE)
  endif()
  infiniops_stage_cuda_style_inputs("${root}" "${manifest}" "${destination}" "${operation}")
endfunction()
