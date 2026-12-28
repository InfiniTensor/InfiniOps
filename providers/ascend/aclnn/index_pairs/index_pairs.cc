#include <infini/ops/contracts/index_pairs.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_gather_nd.h>
#include <aclnnop/aclnn_stack.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::IndexPairs;
constexpr auto device = Device::Type::kAscend;
using Desc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using List = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;

Desc descriptor(const Tensor &tensor) {
  Desc result(BuildAclTensor(tensor), aclDestroyTensor);
  if (!result) throw std::runtime_error("Ascend IndexPairs tensor descriptor failed");
  return result;
}
struct HostFree { void operator()(void *p) const { if (p) aclrtFreeHost(p); } };
struct StreamSync {
  aclrtStream stream;
  ~StreamSync() { if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate(); }
};
#define SUBMIT(op, ...) do { \
  std::uint64_t bytes = 0; aclOpExecutor *executor = nullptr; \
  check(op##GetWorkspaceSize(__VA_ARGS__, &bytes, &executor), #op " query"); \
  if (!executor) throw std::runtime_error(#op " returned no executor"); \
  auto *workspace = eager_.get(context, bytes); \
  check(op(workspace, bytes, executor, stream), #op " submission"); \
} while(false)

class IndexPairsPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit IndexPairsPlan(const Contract::Args &args) : bytes_(args.out.numel() * 16) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    const auto count = args.out.numel();
    if (!count) return;
    const auto stream = static_cast<aclrtStream>(context.stream);
    const auto index_bytes = count * sizeof(std::int64_t);
    void *host = nullptr;
    check(aclrtMallocHost(&host, bytes_), "Ascend IndexPairs control allocation");
    std::unique_ptr<void, HostFree> control(host);
    try {
      check(aclrtMemcpyAsync(host, index_bytes, args.rows.data(), index_bytes,
                             ACL_MEMCPY_DEVICE_TO_HOST, stream), "Ascend IndexPairs row bounds copy");
      check(aclrtMemcpyAsync(static_cast<char *>(host) + index_bytes, index_bytes,
                             args.columns.data(), index_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream),
            "Ascend IndexPairs column bounds copy");
      check(aclrtSynchronizeStream(stream), "Ascend IndexPairs bounds completion");
      const auto *rows = static_cast<const std::int64_t *>(host);
      const auto *columns = rows + count;
      const auto row_size = static_cast<std::int64_t>(args.input.size(0));
      const auto column_size = static_cast<std::int64_t>(args.input.size(1));
      for (std::size_t i = 0; i < count; ++i) {
        if (rows[i] < -row_size || rows[i] >= row_size ||
            columns[i] < -column_size || columns[i] >= column_size)
          throw std::out_of_range("Ascend IndexPairs coordinate out of bounds");
      }
      Tensor packed(context.workspace, Tensor::Shape{count, 2}, DataType::kInt64, context.device);
      auto indices = descriptor(packed);
      auto input = descriptor(args.input);
      auto row_desc = descriptor(args.rows);
      auto column_desc = descriptor(args.columns);
      auto output = descriptor(args.out);
      const aclTensor *parts[] = {row_desc.get(), column_desc.get()};
      List list(aclCreateTensorList(parts, 2), aclDestroyTensorList);
      if (!list) throw std::runtime_error("Ascend IndexPairs tensor list creation failed");
      row_desc.release();
      column_desc.release();
      StreamSync retain_descriptors{stream};
      SUBMIT(aclnnStack, list.get(), std::int64_t(1), indices.get());
      SUBMIT(aclnnGatherNd, input.get(), indices.get(), true, output.get());
      check(aclrtSynchronizeStream(stream), "Ascend IndexPairs completion");
    } catch (...) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate();
      throw;
    }
  }
private:
  std::size_t bytes_;
};
#undef SUBMIT

struct ascend_aclnn_index_pairs final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_index_pairs::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.index_pairs:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          !args.input.IsContiguous() || !args.rows.IsContiguous() ||
          !args.columns.IsContiguous() || !args.out.IsContiguous() ||
          args.out.numel() > std::numeric_limits<std::size_t>::max() / 16 ||
          args.input.size(0) > std::size_t(std::numeric_limits<std::int64_t>::max()) ||
          args.input.size(1) > std::size_t(std::numeric_limits<std::int64_t>::max()) ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend IndexPairs requires bounded contiguous tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<IndexPairsPlan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_index_pairs)
