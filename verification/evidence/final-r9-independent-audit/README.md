# r9 独立复核

稳定性智能体独立读取实际归档、wheel、编译命令和数组，未复用构建智能体的通过判定。实际执行脚本和结果保留为 [stability-final-r9-audit.py](stability-final-r9-audit.py)、[stability-final-r9-audit.json](stability-final-r9-audit.json)，两者hash见 [SHA256.json](SHA256.json)。复制归档后没有格式化或改写脚本。

复核包括SDK的722份原始payload、330份当前核心/测试输入、23项CTest、安装164×2/15配置/50能力检查、三库各60段实际设备指令；模型包1655份payload及独立manifest、wheel实际native字节、139条零缓存编译命令、496份完整词表logits、48个token-only值、16份真实Eagle hidden、四个原拒绝及25目录分类。脚本另核对1171份检查点张量字节，并检查实际非零像素和hidden。

只确认记录内的功能范围。Qwen每组一个8步请求，循环三配置没有全logits；24目录至少一种机制执行不等于全业务覆盖。GPU初筛区间仍不足以授予正式性能资格，`sdk_qualified=false`。
