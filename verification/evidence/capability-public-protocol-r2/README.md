# 原支持域与拒绝行为同源复验

固定旧SDK与最终r9使用同一份`tests/test_lm_capability_domains.cc`，分别完成50项公开协议检查，全部通过：CPU Copy、GPU RowL2、CPU/GPU API-only Bicubic、其它未接入设备Add。检查CanMake、Make、Call、DefaultConfig、显式/AUTO/无效slot、精确异常类型和文本、零Config Clone，以及输入/输出不被改写。没有执行kernel。

该旧实现的`ActiveDevices<Key>`实际只按全局RT能力过滤，不按Key筛选。因此全局已启用设备但无该算子slot时，显式slot查询抛inactive，AUTO返回false；设备全局禁用时查询返回false。测试使用公共RT DeviceEnabled trait，不把Ops的NVIDIA配方开关等同于RT能力。

第一轮r8失败在拒绝前额外Clone配置；原失败和源版本保留于封存包。第二轮使用r20最终源，先旧SDK后r9，四个编译/运行命令全部0退出。安装库hash及全部argv见 [report.json](report.json)，两版输出分别见 [old-run.log](old-run.log)、[r9-run.log](r9-run.log)。

[evidence.tar.gz](evidence.tar.gz) SHA256为 `07c635be535b8db81c67d605ed62e85fb441cdecfc0a955e6f8bf119046e20cc`，含27份payload及manifest；下载后逐一核验，最终源码hash与当前测试相同。它是拒绝协议证明，不是算子执行或发布资格。
