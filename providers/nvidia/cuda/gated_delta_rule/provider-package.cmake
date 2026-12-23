if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CUDA gated delta training requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_gated_delta_rule ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/gated_delta_rule sequence/gated_delta_rule_backward
  PRIVATE_HEADERS ../../../common/cuda_style/gated_delta_rule/geometry.h
    ../../../common/cuda_style/gated_delta_rule/plan.h
    ../../../common/gated_delta_workspace.h ../../../common/workspace.h
    ../../../common/cuda_style/gated_delta_rule/scan.cuh
  SOURCES provider.cc submission.cu LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
