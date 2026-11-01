# r8 完整产品：私有 Add 执行视图验证

r8 仅把原两个 Add slot 的具体类型换成经过审查的私有借用执行适配，其他62个迁移条目、默认路由、公共重载和核心协议保持r7。源包r18 SHA256为 `ea869d94df3b45304e0b14aa2779056ea888f6f8e5340bd2adfa8dfacfce2ca5`。构建完成154个任务，19/19 CTest通过；独立安装消费者在CPU和A100分别164/164，通过12种dtype、广播/stride、精确别名、重载、生命周期及Graph用例。

安装Ops SHA256：`47c7f07fe0dc9cc98c7102a64e6f5761ff95d35fc5120f5aa5e1ae2843f45125`。构建目录DSO的hash不同，因为CMake安装会重写RPATH；首次postflight错误地要求两者相等，失败报告保留在归档。修正驱动使用独立安装清单中的hash，未改制品，随后全部通过。安装消费者实际加载该新SDK；Linux动态符号没有泄露私有适配类型，SDK没有安装私有头。

分别提取旧SDK、冻结r7、完整r8的60段AddKernel设备指令，名称集合及每段机器码逐字相同。CPU OpenMP计算体和CUDA提交体由有界生成器逐字验证，原192份native输入未修改。见 [postflight-report.json](postflight-report.json) 和 [add-execution-audit.json](add-execution-audit.json)。

## 直接旧/新性能初筛

继续使用原冻结Add64基准和runner，CPU0亲和、OMP=1、同样工具链/预热/次数；CPU与GPU各10对AB/BA，测量期间任务独占资源。全部120条输出golden通过，尖峰没有删除。没有用最小实验DSO的结果代替完整r8。

|指标|r8/旧版配对中位比|更慢对数|bootstrap 95%几何均值比区间|
|---|---:|---:|---|
|CPU Call完成|1.00161|6/10|0.99212–1.00383|
|CPU prepared完成|1.04866|10/10|1.03999–1.05651|
|GPU Call批量host提交|0.99360|4/10|0.93419–1.02599|
|GPU prepared批量host提交|1.00431|8/10|1.00219–1.01339|
|GPU Call逐次同步完成|1.00185|7/10|0.99795–1.01257|
|GPU prepared逐次同步完成|0.99764|4/10|0.97970–1.00379|

CPU prepared仍有约4.87%的确认退化，GPU prepared提交也有较小的变慢信号；继续阻止发布。Call接近持平不抵消prepared退化，其他GPU宽区间也不算通过。这是定位问题的十对初筛，尚无正式A/A三会话、冻结样本量或多重比较资格。

r8未重复构建LM：独立审查又在公共 `set_config`、Config Clone次序和未知配置缓存行为中发现缺口，将在后续完整候选修复后统一重编和模型对照。r7的LM证据不自动授予r8资格。原生产checkout、旧SDK和r7均未改写。

[evidence.tar.gz](evidence.tar.gz) 保存实际驱动、两次postflight、消费者/设备指令、原始测量、构建/组装/测试日志；SHA256为 `6142f24a861788443645517af494feeee8ce1898920611d7254ae9ad44737d32`。下载后按 [SHA256.json](SHA256.json) 独立复核706份文件。完整SDK保留于远端独立前缀，未把它混进证据包；本地解包位于ignored `.cache/r8-validation-evidence`。所有结论保持 `sdk_qualified=false`。
