#include <stdexcept>

#include "dspark_workspace.h"

namespace infini::ops {

// The unified model library links this API even in a pruned SDK.
std::unique_ptr<DsparkWorkspace> reserve_dspark_workspace(int, void*) {
  throw std::runtime_error(
      "InfiniOps was built without the DSpark workspace provider");
}

}  // namespace infini::ops
