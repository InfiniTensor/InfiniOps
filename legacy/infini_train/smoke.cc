#include <handle.h>
#include <data_type.h>
#include <tensor.h>
#include <infini/ops.h>
#include <infini/rt.h>

#include <array>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) try {
  using namespace infini::ops;
  namespace rt = infini::rt::runtime;
  if (argc != 2) return 2;
  Device device(Device::Type::kNvidia, std::stoi(argv[1]));
  infini::rt::set_runtime_device_type(device.type());
  auto check = [](auto status) {
    if (status != rt::kSuccess) throw std::runtime_error("InfiniRT error");
  };
  check(rt::SetDevice(device.index()));
  rt::Stream stream{};
  check(rt::StreamCreate(&stream));
  Handle handle;
  handle.set_stream(stream);
  using Matrix = std::array<float, 4>;
  auto allocate = [&]() {
    void *ptr = nullptr;
    check(rt::Malloc(&ptr, sizeof(Matrix)));
    return std::shared_ptr<void>(ptr, [](void *p) { rt::Free(p); });
  };
  auto x = allocate(), y = allocate(), z = allocate();
  auto upload = [&](void *ptr, Matrix data) {
    check(rt::Memcpy(ptr, data.data(), sizeof(data), rt::kMemcpyHostToDevice));
  };
  auto expect = [&](Matrix ref) {
    Matrix result{};
    check(rt::StreamSynchronize(stream));
    check(rt::Memcpy(result.data(), z.get(), sizeof(result), rt::kMemcpyDeviceToHost));
    if (result != ref) throw std::runtime_error("training adapter result mismatch");
  };
  upload(x.get(), {1,2,3,4});
  upload(y.get(), {5,6,7,8});
  const auto f32 = DataType::kFloat32;
  Tensor a(x.get(), {2,2}, f32, device), b(y.get(), {2,2}, f32, device);
  Tensor out(z.get(), {2,2}, f32, device), row(y.get(), {2}, f32, device);
  Add::Call(handle, {}, a, row, out);
  expect({6,8,8,10});
  upload(z.get(), {10,-1,10,-1});
  Gemm::Call(handle, {}, a, b, std::optional<float>{1}, std::optional<float>{1},
             std::optional<int>{0}, std::optional<int>{0}, out);
  expect({29,21,53,49});
  Gemm::Call(handle, {}, a, b, 1.f, 0.f, 0, 1, out);
  expect({17,23,39,53});
  check(rt::StreamDestroy(stream));
  std::cout << "Train Add + Gemm beta=1/0 passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
