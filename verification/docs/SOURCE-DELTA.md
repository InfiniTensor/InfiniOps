# 完整源码的增量传输

入口是 `python -B -m conformance.source_delta`，从 `verification/` 运行。
仅使用 Python 标准库；不调用 Git、不修改 SDK、不执行源码内的脚本。

这里的完整性定义是**全部相对路径、文件集合和文件字节**。不声称恢复原压缩包字节、文件时间、ACL 或文件执行权限。预期 SHA 必须取自已冻结的本地来源记录，不能接收一个文件后再把它自身的哈希作为可信预期值。

## 生成和应用

1. 本地保留父版本和目标版本各自的完整 `.tar.gz` 与原始 manifest。
2. `pack` 先逐项验证两个完整归档都与各自 manifest 相同，再输出全部新增/变化成员、明确的删除列表、原始两份 manifest，以及完整归档和 manifest 的身份。
3. 接收端从已验证的、没有额外文件或目录的父快照建立新树。父快照内有 `.git`、构建输出、缓存、额外空目录、缺失文件、篡改或符号链接时都会拒绝；不做自动忽略。
4. `apply` 将未变化文件复制到新容器，加入变化文件，按目标文件集合自然排除删除项。不会硬链接或写入父树。完整核对目标，并再次核对父树后，才发布 `report.json`。
5. 构建前再运行 `check`。构建目录和依赖缓存必须放在 `source/` 外。

```sh
python -B -m conformance.source_delta pack \
  --parent-archive parent.tar.gz --parent-manifest parent.manifest.json \
  --target-archive target.tar.gz --target-manifest target.manifest.json \
  --output parent-to-target.delta.tar.gz

python -B -m conformance.source_delta apply \
  --archive parent-to-target.delta.tar.gz --parent-root parent-container/source \
  --output target-container \
  --expected-delta-sha256 DELTA_SHA \
  --expected-parent-manifest-sha256 PARENT_MANIFEST_SHA \
  --expected-target-manifest-sha256 TARGET_MANIFEST_SHA

python -B -m conformance.source_delta check \
  --source-root target-container/source --manifest target-container/manifest.json \
  --expected-manifest-sha256 TARGET_MANIFEST_SHA
```

输出容器始终必须不存在。完成后含 `source/`、原字节 `manifest.json` 和 `report.json`。构建消费者必须检查退出码和 `EXACT_SOURCE_TREE_VERIFIED` 状态；异常或中断留下的无完整报告容器不能作为成功输入，也不能原地重试覆盖。

完整 CTest 中的固定五源 inventory 重扫可通过绝对路径环境变量 `INFINIOPS_TEST_STACK_SOURCES` 指向树外的已锁定缓存。显式指定后，空值、相对路径、缺失目录/lock/baseline 或源码污染都会失败；未指定时才保留原有本地 `.cache/sources` 的可选行为。正式隔离构建应设置此变量，并记录五份完整文件哈希，避免把缺缓存造成的跳过当成回归通过。

`apply` 报告固定标明 `remote_full_archive_bytes_verified: false`。目标完整归档 SHA 仅表示生产端验证过的本地归档身份；接收端实际验证的是**完整父树 + 增量包 + 完整目标 manifest**。不能将其改写为“远端已校验未传输的完整 gzip”。所有命令均保持 `sdk_qualified: false`。

## 完整恢复和失败处理

```sh
python -B -m conformance.source_delta restore \
  --archive parent.tar.gz --manifest parent.manifest.json \
  --output fresh-parent-container \
  --expected-archive-sha256 PARENT_ARCHIVE_SHA \
  --expected-manifest-sha256 PARENT_MANIFEST_SHA
```

`restore` 真实校验完整归档字节，报告中的 `remote_full_archive_bytes_verified` 才为 `true`。恢复也只能创建新容器，不覆盖污染的父树或已有结果。新树在独立暂存目录构建，目标容器以排他创建方式保留，完成报告最后写入；失败不会修改父源码或 SDK。该机制要求任务目录不被其他进程同时写入；不充当对抗同机恶意写入者的文件系统沙箱。

模块拒绝路径穿越、绝对路径、跨平台不安全名称、文件/目录冲突、大小写冲突、重复 JSON/归档项、符号链接、归档硬链接、非普通文件、缺失或额外 payload、错误删除列表和超过上限的归档。

## 已执行的验证

- Windows：verification 全套 165 个测试通过；两个符号链接子例因系统权限跳过。
- Linux：工具 15 个测试全部通过，符号链接子例实际执行，无跳过。
- 真实 r28→r29：22 个变化/新增成员，4,809,736 字节增量包；目标完整包 28,499,021 字节，传输减少约 83%。
- 重建的 6,576 个文件与 r29 完整 manifest、独立读取的完整归档及完整恢复树一致；原 192 个 native 输入、65 个公共输入锁再次通过。
- 真实父树污染负例返回 2、不发布目标；去掉专用负控文件后父树完整复核通过。r15 的 176 个安装文件前后哈希不变。

这组 r28→r29 没有删除成员；删除语义由受控测试单独覆盖，不把零删除的真实快照当作删除证明。原始 Linux 证据在任务的 `source-delta-validation-r1`；测试只验证传输完整性，不代表任何算子、模型或性能资格。
