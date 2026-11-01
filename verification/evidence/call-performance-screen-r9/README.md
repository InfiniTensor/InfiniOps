# r9 完整 SDK、对象协议与调用性能初筛

r9安装Ops为 `50017bee6384d3c82c545ecb128539ff98f6972ce1bea9d4280542d64baea822`。最终构建使用源包r20，SHA256 `a8628dcccc9b120750aa79556da3a931d8564d6ef6d213992dfc1c9d8b27b96d`。原192个native输入和65个声明输入未修改，RT/CCL/sampling/TVM等沿用精确固定字节；SDK组装清单见 [assembly-report.json](assembly-report.json)。

## 实际闭环

- 完整CUDA构建188任务完成，23/23 CTest通过。原生CPU13/NVIDIA51、状态/量化/Attention/Graph、跨重载39项、资源11项、配置及继承机制均进入本轮测试。
- 安装后独立公开消费者：Add CPU/GPU各164项、12种dtype；配置CPU9/GPU6；支持查询/拒绝50项。没有将未执行的API-only条目计为kernel成功。
- 配置修复恢复选择零Clone、构造后唯一Clone、实际slot、即时setter所有权；未知派生属性不被切片或借用到prepare以后，strict与legacy可变配置隔离。
- 第一轮r19构建在内部Conv1d继承类处失败，完整保留 [first-build-failure.json](first-build-failure.json) 和原始日志。r20将配置所有权入口放到不依赖公开执行族的PlanState，再由已知契约转发，新增无公开契约辅助类回归；没有给内部类虚造公共声明。
- old/r7/r9三库各60段AddKernel机器指令的名称集合及每段字节完全相同；Linux未导出Add私有适配类型，未安装私有头。见 [postflight-report.json](postflight-report.json)。

## 直接旧/新测量

固定原Add64基准/runner、ABI0、Release、CPU0亲和、OMP=1；CPU与GPU各10对AB/BA。测量期间没有模型/编译作业；全部120条输出通过golden，离群值未删除。

|指标|r9/旧版配对中位比|更慢对数|bootstrap 95%几何均值比区间|
|---|---:|---:|---|
|CPU Call完成|0.92423|0/10|0.91584–0.93381|
|CPU prepared完成|0.95292|0/10|0.94011–0.95934|
|GPU Call批量host提交|0.99755|4/10|0.99018–1.02957|
|GPU prepared批量host提交|1.00204|7/10|0.99904–1.00790|
|GPU Call逐次同步完成|1.00313|7/10|0.99856–1.00562|
|GPU prepared逐次同步完成|1.00293|8/10|0.99978–1.07165|

此前CPU Add的确认退化在本轮初筛不再出现；不能把收益单独归因于某一项配置修改或推广到所有算子。GPU各区间跨1，其中部分上界明显超过1%测量分辨率，属于证据不足，不能宣布无回退。这里没有正式A/A三会话、冻结样本量或多重比较，也未完成模型/服务性能与长稳门槛；始终 `sdk_qualified=false`。

当前固定provider/config查询按纯且幂等契约使用。兼容CanMake/Make在选择与Registry校验阶段仍可能重复调用supports；不承诺非幂等自定义回调的调用次数等同旧实现。没有把此类回调伪测为兼容；其协议与冷路径性能需要单独完善。

[evidence.tar.gz](evidence.tar.gz) 为722份原始文件的封存包，SHA256 `d8a8ed4c64b07e39467d770a7dd5f40de0bc7b986e413315dc288065ae72f1fe`。按 [SHA256.json](SHA256.json) 下载后逐文件复核；大SDK未混入该包，模型/wheel证据另见 [最终功能报告](../../baseline/lm-candidate-r9-functional-result.json)。r7/r8、r19失败及旧生产SDK均未覆盖。
