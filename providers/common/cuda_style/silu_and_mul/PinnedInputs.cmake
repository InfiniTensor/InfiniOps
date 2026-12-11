include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../PinnedInputs.cmake")

function(infiniops_stage_cuda_style_silu_inputs root manifest destination)
  infiniops_stage_cuda_style_inputs("${root}" "${manifest}" "${destination}" "SiLU")
endfunction()
