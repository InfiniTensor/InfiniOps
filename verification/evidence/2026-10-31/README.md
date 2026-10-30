# 2026-10-31 实施证据

这些是实际执行记录，不是首版LM替换合格证明。

- `host-preflight.json`：固定内网26节点，8×A100-SXM4-40GB、NVLink，CUDA12.9、
  GCC13.3、CMake3.31.6、xmake2.9.9；采集时无GPU占用。不是资源预留。
- `linux-foundation-r2/`：首次Linux实跑因inventory路径排序差异失败，保留原报告。
- `linux-foundation-r3/`：修复后67项conformance测试、11项SDK Python测试通过；
  固定RT真实编译、安装，新核心实编，安装消费者与外部provider完整集成通过。
- `sdk-integration.json`记录两个provider共享8个数值用例、外部包仅一个.cc、
  核心/公共声明/公共suite在接入期间零修改，以及实际RT头和动态库hash。

上传源码包SHA256：
`e44d8592bb9235630d7c87b14898f18b596980e4cc51c23e53e49d8c289a8665`。
源码包不包含SSH配置、key、开发工具或旧生产制品。逐命令日志及其hash随报告保存。

RT此轮构建为CPU。A100仅作为Linux构建主机：尚未执行新库GPU算子、InfiniLM全量
构建、模型推理、A/A或A/B性能数据、24h/72h长稳及恢复。旧SDK构建器单测使用替身
runner，不是旧SDK实机构建成功证据。
