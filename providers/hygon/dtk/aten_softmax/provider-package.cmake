include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
infiniops_hygon_linked_torch_provider(hygon_dtk_aten_softmax softmax.cc
  "reduction/softmax;reduction/softmax_cast")
