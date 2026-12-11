include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
infiniops_hygon_linked_torch_provider(hygon_dtk_aten_fill_from_tensor
  fill_from_tensor.cc creation/fill_from_tensor)
