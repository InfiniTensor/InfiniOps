# n0-parity · N0 对拍骨架（CPU / numpy）

无 GPU、无 ntops 也能先把 LayerNorm / GELU-tanh / 融合残差 LayerNorm 的正确性钉死。

## 跑法

```bash
python3 n0_parity.py --selftest        # 全量自检；--quiet 只看汇总
python3 -c "import n0_reference"       # 作为库导入（无需参数）
```

自检覆盖 C∈{1152,768,1000}（1152=MiniCPM-V-2_6 vision_config.hidden_size）、
B∈{1,2}、N∈{1,7,1024,1025}、eps∈{1e-6,1e-12}，共 438 项（含组 5 residual_out 回写口径 96 项，见下），
输出"通过/失败项数"。

## 口径

- 参考：`n0_reference.py`，float64，LN 对最后一维 C 归约，var 为 biased 口径（同 torch.nn.LayerNorm）。
- `gelu_tanh` 与 HF `gelu_pytorch_tanh` 同式：`0.5x(1+tanh(√(2/π)(x+0.044715x³)))`。
- `fused_add_layer_norm` 刻意用单遍累加（s1/s2）求 mean/var，与 `layer_norm`（两遍法）
  数值路径不同，因此"fused == layer_norm(x+r)"是**非平凡**不变式（var 单遍法已 clamp ≥0）。
- 含 inf/nan 的输入一律抛 ValueError，不做静默传播；非正 eps 同样拒绝。
- N=1（单 token）不是退化（LN 按最后一维 C 归约）；真正的单元素退化是 C=1（var≡0 → 输出=bias）。
- **组 5（设计稿附录 B.3.1/B.5）**：`fused_add_layer_norm_residual` 返回 (y, residual_out)。
  断言 residual_out == cast(fp32(x)+fp32(r), dtype) **逐位一致**（fp64 路径即 x+r 精确相等），
  且主输出统计量基于回写后的 rounded 值（与 RMS 版融合算子同口径）；C∈{768,1024,1152}、N∈{1024,1025}。

## dtype 误差界来源（按 max|ref| 归一的相对误差）

- fp32 ≤1e-5、bf16 ≤1e-2、fp16 ≤1e-3：分别对应三种精度的机器精度量级
  （fp32 2^-24、bf16 2^-8、fp16 2^-11），界取"机器精度的若干倍"作为余量。
- `to_dtype` 只模拟**存储精度**：fp32/fp16 用 numpy 往返，bf16 用 float32 位模式
  截断到高 16 位（round-to-nearest-even）。模拟的是"输入已是该精度"，
  不覆盖 kernel 内部累加顺序差异——那部分等真机对拍时用下面的替换法验证。
- fp16 对 |x|>65504 会溢出为 inf；本目录的用例数值范围（~N(0,1)）不会触发。

## 与真机 kernel 对拍

保持 `n0_parity.py` 用例与容差不动，在 `n0_reference.py` 旁新增
`n0_kernel.py`（包装 NineToothed 生成 kernel 的 Python 调用），把
`n0_parity.py` 顶部 `from n0_reference import ...` 换成 kernel 包装
（或用环境变量切换），重跑同一套 438 项即可。

> AI生成

> 注：部分内容可能由AI生成
