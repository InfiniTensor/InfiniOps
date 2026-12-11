# CPU 组合残差归一化

源码包为既有 `FusedAddRmsNorm` 契约增加一个显式选择的 FP32 CPU provider。
它使用本次装配的冻结 Registry 准备 `AddV2` 和 `RmsNorm`，依次把和写回 residual，
再把归一化结果写回 input。省略权重时，计划拥有一份长度等于归一化宽度的全 1 权重。
当前子计划均无需临时 workspace。准备和执行使用相同设备，执行失败直接向调用者传播。

安装消费样例从 SDK 目录生成现有公共 fixture，验证有权重和无权重、填充保护、地址重绑，
并确认缺少存储或子算子不接受的布局在写入前拒绝。这些用例显式选择宿主已有子算子。
另有独立用例仅注册私有子实现，验证 Registry 释放后计划仍可执行，并覆盖缺少子实现
及循环依赖的拒绝。宿主旧接口的默认项保持原配置。

```bash
cmake -S examples/external_composed_norm/consumer -B build/composed-norm \
  -DCMAKE_PREFIX_PATH=/path/to/installed/sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build/composed-norm
ctest --test-dir build/composed-norm --output-on-failure
```

Windows 执行时将 SDK 与 InfiniRT 的 DLL 目录放入 `PATH`。验证范围是 CPU float32。
实现包有一个实现文件和一个包清单，独立消费验证另有三份构建与测试文件。
