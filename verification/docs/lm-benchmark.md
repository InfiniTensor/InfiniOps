# 固定 LM 端到端性能观测入口

`tools/benchmark_lm.py` 使用固定 InfiniLM
`1b005e15ad3a0f965935a645d46f3b69abe12314` 的公开 Python API，原 LM、wheel
与 SDK 均不修改。它采集模型 API 的墙钟时间与完整原始样本，始终输出
`performance_qualified: false`。成功状态 `OBSERVATIONS_RECORDED` 仅表示采集完成、
制品守卫和逐请求校验通过，不表示性能无退化，也不能替代正式非劣性门禁。

## 本版范围

- 一个配置文件对应一个模型、一个等长静态批 profile；B=1..8（计划验证 1/3/8），
  TP=1/2，eager 或 Graph。每个新进程加载模型一次，运行多个请求。
- 支持固定检查点与 `small_lm_fixtures.py` 生成的小权重结构用例。先在旧版实测
  目标批大小、长度和 Graph 域；不支持/OOM 必须失败，绝不降到 B=1。
- 首轮真实检查点为此前锁定的 **Qwen3-14B**；沿用其锁和原 prompt 的确切 token ID。
  小结构用例计划 prefix=17/128/512、decode=128。检查 token ID 均小于 vocab_size。
  既有 `llama` 静态 fixture 的位置上限是 512，只能先用 prefix17/128；prefix512
  需要另建并锁定 `max_position_embeddings=1024` 的 `llama_1024` 副本，旧资产不改。
  仅调大 KV maxlen 不能扩展模型位置域。`qwen3_flash` 原为 paged+flash-attn，当前
  static/default 入口明确拒绝，不能改成默认 attention 后沿用原能力名称。
- 同一 prompt 独立复制给批内每一行；没有 padding、变长调度、continuous batching、
  服务排队、SSM/paged 状态、多模态、speculative、取消或随机采样性能资格。
- `decode_tokens=128` 表示 prefill 产生第一个输出，再执行 128 次 decode，
  因此每行共记录 129 个输出 token；固定长度忽略 EOS，不隐式提前停止。

## 测量语义

每个进程分别记录 engine 创建、权重加载及初始图编译、首次请求、预热请求、稳定请求。
每个请求输入和所有 metadata 都在计时外新建。计时前同步全部 TP 设备；prefill 完成后
同步全部设备并划分区间；整个 decode block 末尾再同步全部设备。decode 循环内只有原
`forward_raw`、上一步输出的 `[B,1]` view 和结果引用保存，没有 runner 新增的逐 token
readback、日志、校验或同步。原模型返回值为借用 view；采集后验证 token 输出存储没有
重用，若重用则明确失败，不把覆盖后的输出当正确 trace。

**原 LM 自身每步已有 CPU token 复制和 rank-0 stream 同步**，runner 保留并计入时间。
这测的是公开模型 API 完成延迟，不能称纯 GPU kernel 时间。`request_ns` 为
`prefill_ns + decode_ns`，没有 tokenization、输入创建、reset/compile、校验、日志或
服务调度时间；首次加载/初始图创建单列，不等同完整进程启动 TTFT。

固定公开 `reset_cache()` 会在权重就绪时沿用 RankWorker 线程，重置模型缓存并重新编译
执行图；这不等于清空线程内 Ops 计划缓存。R5 的实机计数已验证两个样例的稳态准备次数
为零，见[残余开销诊断](../../docs/LM-RESIDUAL-DIAGNOSIS-20261104.md)。后续每次请求都使用它，
`reset_and_recompile_ns` 单列且不计入 forward 区间。`stable_reset_request` 表示
进程/权重/运行库已经预热，**不表示跨请求复用了同一个 GraphExec**。请求内的 decode
必须逐步观察到 rank-0 hardware graph segment；只有 `graph=true` 不算证明。
报告保留每步 execution report，TP 其他 rank 的图拓扑尚无公开独立观测。

计时结束后读取 token trace；全部计时请求完成后再重置并做单独正确性请求，每步读取
完整最后位置 logits，检查 finite、greedy argmax、逐位 float32 logits hash 与 token。
旧/新进程的完整 trace 必须完全相同。原始时间包括尖峰、首次和 warmup，不做过滤。
仅保存最后一步 logits 数组，所有步骤都有完整 logits 字节 hash；它不替代既有完整
logits 功能归档。任一失败保存已完成的原始样本和非零退出，不自动重试或回退。

## 配置与执行

先固定批大小、prompt IDs、decode、TP/Graph、block/请求次数与工具源码，再运行 A/A。
每 block 的独立进程顺序固定为 baseline/candidate/candidate/baseline（ABBA）。
A/A 两标签使用同一旧 wheel；A/B 必须提供该 A/A 成功报告的 SHA，且协议 fingerprint
与基线 wheel 完全相同。该门禁只验证已先完成同协议 A/A；噪声是否足够、正式 epsilon
和独立会话数量须另行审核，不能凭 A/A 采集成功放行性能。

下面是结构样例，路径与 SHA 必须替换为实际锁定值，prompt 必须使用冻结的完整序列：

```json
{
  "schema_version": 1,
  "comparison": "aa",
  "calibration": null,
  "output_root": "/task/lm-screen/aa-qwen-tp1-eager-b1",
  "environment_lock": "/task/model-inputs/environment.lock.json",
  "environment_lock_sha256": "<64 lowercase hex>",
  "model": {
    "kind": "checkpoint",
    "root": "/models/Qwen3-14B",
    "lock": "/task/model-inputs/qwen3-14b.lock.json",
    "lock_sha256": "<64 lowercase hex>"
  },
  "artifacts": {
    "baseline": {
      "wheel": "/task/old/dist/infinilm.whl",
      "wheel_sha256": "<64 lowercase hex>",
      "build_report": "/task/old/report.json",
      "build_report_sha256": "<64 lowercase hex>",
      "installed_root": "/task/old-venv/lib/python3.12/site-packages"
    },
    "candidate": {
      "wheel": "/task/old/dist/infinilm.whl",
      "wheel_sha256": "<same old wheel hash>",
      "build_report": "/task/old/report.json",
      "build_report_sha256": "<same old report hash>",
      "installed_root": "/task/old-venv/lib/python3.12/site-packages"
    }
  },
  "runtime": {
    "cuda_root": "/usr/local/cuda-12.9",
    "nccl_library": "/task/locked/nccl/libnccl.so.2",
    "nccl_sha256": "<64 lowercase hex>",
    "visible_devices": "1",
    "tensor_parallel_size": 1,
    "pid_namespace": {
      "strategy": "direct_local_pid",
      "namespace": "pid:[4026540591]",
      "nvidia_smi_sha256": "7896b7cdd9cb84b1e0fbc4baf91dfa3039b44ab6641cd08d7cc1dd23f81d6deb",
      "probe_stdout": "/home/whj/infiniops-validation-20261031/lm-complete-20261102-r1/pid-metrology-r2/stdout.log",
      "probe_stdout_sha256": "e5850414cbe30d3f55614e85ccf0c075754ce882ced271325db23c0392b7efba",
      "probe_script_sha256": "5dc7a89436ef0953e990e35c50b83d4d4283e9e97d00a1fd9d47d3c9b01e5274"
    }
  },
  "protocol": {
    "blocks": 2,
    "requests_per_process": 3,
    "warmup_requests": 1,
    "prompt_token_ids": [1, 7, 13],
    "batch_size": 1,
    "decode_tokens": 128,
    "max_cache_len": 1024,
    "graph": false,
    "attention_backend": "default"
  }
}
```

建议首轮固定 `blocks=2/requests=3/warmup=1`：每次 A/A 或 A/B 共 8 个独立进程，
每标签 4 个；每进程 1 次首次、1 次预热、3 次稳定请求。需运行编排者先冻结，不依据
候选数据增减。它仍不是正式 30 配对、3 会话资格。A/B 只换 candidate 制品、全新
output_root、`comparison="ab"` 与
`calibration={"report":"<AA report.json>","sha256":"<AA report hash>"}`。
所有会影响请求的字段保持不变。每 profile 独立 A/A→A/B，不能把 TP1 的 A/A 用于 TP2。

```sh
python3 -B -S verification/tools/benchmark_lm.py validate aa.json
python3 -B -S verification/tools/benchmark_lm.py run aa.json
python3 -B -S verification/tools/benchmark_lm.py run ab.json
```

`validate` 只验 schema，不访问模型或 GPU。`run` 才逐字节校验锁与 wheel；环境锁沿用
`model-runtime-inputs.lock.json` 格式，模型锁沿用 `run_lm_model.py`，小模型锁为原
`fixture.lock.json`。controller 使用锁中 Python 启动隔离 worker，每个标签只导入
选定 wheel。`installed_root=null` 时从原 wheel 解包；非空时允许 `pip --no-deps`
安装新增/改写的 dist-info（RECORD/INSTALLER 等），原 Python/native 字节仍必须完全
一致，包内额外模块拒绝。运行依赖来自同一锁定 runtime venv，不混用新旧 venv 依赖。
worker `-I -B -X pycache_prefix=<fresh empty path>` 防止读取既有未锁 pyc。

每个 worker（包括每个旧版进程）启动前，controller 先固定等待 2 秒，让前一个已退出
进程的驱动 utilization 采样窗口结束，然后两次只读查询选卡（间隔 2 秒）。两次都必须
GPU utilization=0、memory.used<=256 MiB、没有 compute PID；未知字段或命令失败均拒绝。
不是等待到空闲的重试策略，也不预留设备或强抢锁。UUID/BDF 在整个 A/A、A/B 中固定，
A/B 必须继续使用 A/A 中观察到的相同物理卡。

worker 加载完毕、尚未计时，以及全部执行/校验结束后，各查询一次选卡。每张卡都必须
观察到本 worker PID，且无外来 compute PID；UUID/BDF 不得漂移。所有查询 argv、退出码、
stdout/stderr、时间戳和选卡 PID 都进入报告。温度、SM/显存时钟、功耗/功耗上限另查并记录，
驱动不支持时标记 `UNAVAILABLE` 或逐字段 `PARTIAL`，不会填默认数值冒充成功观测。
这些仅是**边界快照**，不是持续监控或独占证明；计时区间内不查询设备，不调整时钟，
不终止其他任务。运行编排者仍须安排独占窗口，正式性能资格仍不由本工具授予。

容器 PID 不一定等于 NVML 报告的宿主 PID。本次主审在同一服务器以独立 GPU7 微型 CUDA
allocation/sync/free 仪表确认了 `direct_local_pid`，示例中的 namespace、查询可执行文件
SHA、原始纯 JSON stdout SHA 与仪表脚本 SHA 绑定该证据，并进入协议 fingerprint。
worker 读取 `/proc/self/status` 的 Pid/Tgid/NSpid 和 `/proc/self/ns/pid`，要求与已证明的
namespace 和链深度一致，前后保持不变；仅允许该 worker 的 local PID。不会把 NSpid
中的所有整数加入 allowlist，也不会推算 host/container PID 偏移。未知映射明确报
`OWNER_NAMESPACE_UNRESOLVED` 并停止。示例证据不适用于任意其他容器、重建 namespace
或替换查询工具后的环境；这些变化需新的实测映射证据及审核，不能修改数值绕过。

实际 `/proc/self/maps` 的项目库必须精确来自该 wheel；系统/CUDA/NCCL 字节前后记录并
跨进程核对。输入树前后守卫；已有输出目录禁止覆盖。每个 worker 启动、engine 初始化、
权重加载开始/结束、每个请求结束都会输出 `BENCH_PROGRESS`，不会在计时 decode 内打印。

报告保留 9 类 block 比率：engine prepare、load/finalize/initial Graph，首次
prefill/decode/request，稳定 prefill/decode/request/reset-and-recompile。比率为该类
原始样本的几何均值 candidate/baseline，比率>1表示更慢；warmup 原始值保留且单独标记。
同一进程内请求相关，ABBA block 才是这里的过程分组；不能把 128 tokens 或多个请求冒充
独立会话/独立配对。正式发布性能门槛仍由 `conformance/performance.py` 的冻结协议独立
评估。本工具本地单测仅证明采集、schema 与拒绝边界，不是模型或硬件性能证据。
