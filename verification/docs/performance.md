# 性能证据门禁 v1

`conformance.performance.assess(document)` 只使用 Python 标准库，返回 `PASS`、
`FAIL`、`INCONCLUSIVE` 或 `INVALID`。调用 CLI 只允许 `PASS` 返回退出码 0。
该模块验证计算和证据一致性，不执行硬件测试，不证明实际加载了指定制品。

## 两阶段输入

先用 `phase: "calibrate"` 进行 A/A 校准：

```json
{
  "schema_version": 1,
  "phase": "calibrate",
  "protocol": {
    "protocol_id": "a100-tp2-release-001",
    "baseline_artifact": "immutable-baseline-id",
    "candidate_artifact": "immutable-candidate-id",
    "family_confidence": 0.95,
    "log_ratio_model": "independent_normal",
    "metrics": {
      "model1.prefill.p50": {"direction": "lower", "class": "stable"},
      "model1.throughput": {"direction": "higher", "class": "stable"}
    }
  },
  "baseline_artifact": "immutable-baseline-id",
  "candidate_artifact": "immutable-baseline-id",
  "samples": {
    "model1.prefill.p50": [],
    "model1.throughput": []
  }
}
```

示例空列表故意不是合格证据。每个列表必须提供至少 30 个配对运行，跨至少 3 个
会话；每次独立运行生成一个聚合观测。每条记录如下：

```json
{"run_id":"aa-001","baseline_session":"session-1","candidate_session":"session-1","baseline":100.2,"candidate":100.1}
```

两臂必须来自相同会话；各指标必须包含完全相同的 run/session 清单；单个指标
不得有重复 run。正有限数值是唯一允许的观测值。一次运行内的请求不能伪装成
多次独立运行；计时协议、热身、请求量、随机化顺序和独立性由采集系统负责。
`stable` 的分辨率上限为 1%；`cold`、`tail` 为 2%。这是噪声质量上限，
不是可接受的已确认退化预算。上层还可以要求更严格的实验质量。

成功校准输出 `frozen_protocol` 和 `protocol_fingerprint`。冻结协议包含原始
A/A 数据、方向和 A/A 导出的每指标 `epsilon`。A/A 两臂必须是同一基线制品；
协议中预先指定随后要评估的候选制品。A/A 显著漂移或噪声超过上限时不产生
冻结协议。不得在看过 A/B 之后重新选择指标族、候选、方向或噪声阈值。

评估文件使用以下结构：

```json
{
  "schema_version": 1,
  "phase": "evaluate",
  "frozen_protocol": {},
  "protocol_fingerprint": "sha256:...",
  "baseline_artifact": "immutable-baseline-id",
  "candidate_artifact": "immutable-candidate-id",
  "samples": {"model1.prefill.p50": [], "model1.throughput": []}
}
```

填入校准输出和新的 A/B 数据，A/B 不能复用 A/A run ID。各会话的运行数分布
必须与 A/A 冻结设计相同，不能事后追加样本或改变会话配额来追求通过。模块重新计算 A/A，
因此即使重算 fingerprint，单独篡改 `epsilon` 也会失败。**调用者必须将事先批准
的 fingerprint 保存在候选提交之外，并核对本次输入。** 自洽 JSON/hash 不证明
事先冻结，也无法阻止提交者伪造整套 A/A 数据。制品 ID 必须由上层映射到已验证
的不可变制品；这里仅检查 ID 一致性。JSON 文件读取层还应拒绝重复对象键。

## 统计含义与判定

较低为优的指标使用 `log(candidate) - log(baseline)`，较高为优的指标反号。
因此正数统一表示退化。估计量是各独立运行聚合值的平均 log-ratio，亦即几何
平均相对变化；不是混合所有请求后重新估计某个全局 p99。

使用自由度 N−1 的 Student-t 区间，数值计算不完全 beta 函数与 t 分位数；
指标族固定为 M 个指标，以每尾 `0.05/(2*M)` 作 Bonferroni 校正，得到整个
族同时至少 95% 的覆盖率。**这个覆盖率以独立、正态的运行级 log-ratio 为
前提**。`N >= 30` 不证明假设，`independent_normal` 是采集协议的显式声明。
存在自相关、会话共同偏移、严重长尾或挑样本时，应修正实验设计；不能据此
宣称分布无关覆盖率。跨指标相关不破坏 Bonferroni 的族错误率控制。

A/A 的 `epsilon = exp(max(abs(L_aa), abs(U_aa))) - 1`，随后保持冻结。
A/B 区间 `[L, U]` 按顺序判定：

1. `L > 0`：`FAIL`，任何已确认退化都失败，即使幅度小于 epsilon。
2. 否则 `U <= log(1 + epsilon)`：`PASS`，没有确认退化且排除了超过分辨率的退化。
3. 其余：`INCONCLUSIVE`，非零退出，不能当成通过。

任何指标 FAIL 导致整体 FAIL；否则任一 INCONCLUSIVE 导致整体 INCONCLUSIVE。
改善不能抵消其他指标回归。PASS 不是数学上的零退化证明。该统计门禁也不覆盖
已经通过其他证据确认的额外同步、拷贝或资源回归；这些问题仍可阻断发布。
