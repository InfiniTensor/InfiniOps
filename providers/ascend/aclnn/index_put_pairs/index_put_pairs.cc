#include <infini/ops/contracts/index_put_pairs.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_index_put_impl.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::IndexPutPairs;
constexpr auto device = Device::Type::kAscend;
using Desc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using List = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;

Desc descriptor(const Tensor &tensor) {
  Desc result(BuildAclTensor(tensor), aclDestroyTensor);
  if (!result) throw std::runtime_error("Ascend IndexPutPairs tensor descriptor failed");
  return result;
}
struct HostFree { void operator()(void *p) const { if (p) aclrtFreeHost(p); } };
struct StreamSync {
  aclrtStream stream;
  ~StreamSync() { if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate(); }
};

class IndexPutPairsPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    const auto count = args.rows.numel();
    if (!count) return;
    const auto stream = static_cast<aclrtStream>(context.stream);
    const auto index_bytes = count * sizeof(std::int64_t);
    void *host = nullptr;
    check(aclrtMallocHost(&host, index_bytes * 2), "Ascend IndexPutPairs control allocation");
    std::unique_ptr<void, HostFree> control(host);
    try {
      check(aclrtMemcpyAsync(host, index_bytes, args.rows.data(), index_bytes,
                             ACL_MEMCPY_DEVICE_TO_HOST, stream), "Ascend IndexPutPairs row bounds copy");
      check(aclrtMemcpyAsync(static_cast<char *>(host) + index_bytes, index_bytes,
                             args.columns.data(), index_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream),
            "Ascend IndexPutPairs column bounds copy");
      check(aclrtSynchronizeStream(stream), "Ascend IndexPutPairs bounds completion");
      const auto *rows = static_cast<const std::int64_t *>(host);
      const auto *columns = rows + count;
      const auto row_size = static_cast<std::int64_t>(args.out.size(0));
      const auto column_size = static_cast<std::int64_t>(args.out.size(1));
      std::set<std::pair<std::int64_t, std::int64_t>> seen;
      for (std::size_t i = 0; i < count; ++i) {
        if (rows[i] < -row_size || rows[i] >= row_size ||
            columns[i] < -column_size || columns[i] >= column_size)
          throw std::out_of_range("Ascend IndexPutPairs coordinate out of bounds");
        const auto row = rows[i] < 0 ? rows[i] + row_size : rows[i];
        const auto column = columns[i] < 0 ? columns[i] + column_size : columns[i];
        if (!seen.emplace(row, column).second)
          throw std::invalid_argument("Ascend IndexPutPairs duplicate coordinates unsupported");
      }
      auto output = descriptor(args.out);
      auto row_desc = descriptor(args.rows);
      auto column_desc = descriptor(args.columns);
      auto values = descriptor(args.values);
      const aclTensor *parts[] = {row_desc.get(), column_desc.get()};
      List indices(aclCreateTensorList(parts, 2), aclDestroyTensorList);
      if (!indices) throw std::runtime_error("Ascend IndexPutPairs tensor list creation failed");
      row_desc.release();
      column_desc.release();
      StreamSync retain_descriptors{stream};
      std::uint64_t bytes = 0;
      aclOpExecutor *executor = nullptr;
      check(aclnnIndexPutImplGetWorkspaceSize(output.get(), indices.get(), values.get(), false, false,
                                              &bytes, &executor), "Ascend IndexPutPairs query");
      if (!executor) throw std::runtime_error("Ascend IndexPutPairs missing executor");
      auto *scratch = eager_.get(context, bytes);
      check(aclnnIndexPutImpl(scratch, bytes, executor, stream), "Ascend IndexPutPairs submission");
      check(aclrtSynchronizeStream(stream), "Ascend IndexPutPairs completion");
    } catch (...) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate();
      throw;
    }
  }
  bool capture_safe() const override { return false; }
};

struct ascend_aclnn_index_put_pairs final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_index_put_pairs::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.index_put_pairs:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          !args.out.IsContiguous() || !args.rows.IsContiguous() ||
          !args.columns.IsContiguous() || !args.values.IsContiguous() ||
          args.rows.numel() > std::numeric_limits<std::size_t>::max() / 16 ||
          args.out.size(0) > std::size_t(std::numeric_limits<std::int64_t>::max()) ||
          args.out.size(1) > std::size_t(std::numeric_limits<std::int64_t>::max()) ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend IndexPutPairs requires bounded contiguous tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<IndexPutPairsPlan>();
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_index_put_pairs)
