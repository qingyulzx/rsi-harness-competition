# 智训引擎 RSI Challenge · Harness 对照版本

- [v0.2.0 源码及复现说明](versions/v0.2.0/README.md)：已完成首次试运行的 Harness，用于只更换基础模型的对照。
- [v0.3.0 源码及复现说明](versions/v0.3.0/README.md)：加入公开验证诊断和有界的损失函数实验，用于固定 27B 后的 Harness 对照。
- [v0.4.0 源码及复现说明](versions/v0.4.0/README.md)：按宿主预算设计候选，实测后由模型决定取舍。见 [v0.4.0 实验记录](docs/rsi-harness-experiment-record-0.4.0.md)。
- [v0.4.1 单候选对照](versions/v0.4.1/README.md)：每轮只训练一个候选，保留实测后决策。见 [v0.4.1 实验记录](docs/rsi-harness-experiment-record-0.4.1.md)。
- [27B 对照试运行方案](docs/rsi-harness-experiment-plan-27b.md) 与 [v0.3.0 离线训练记录](docs/rsi-harness-experiment-record-0.3.0.md)。
- [v0.4.2](versions/v0.4.2/README.md) · [试运行说明](docs/rsi-harness-experiment-record-0.4.2.md)
- [v0.2.1](versions/v0.2.1/README.md) · [试运行说明](docs/rsi-harness-experiment-record-0.2.1.md)
- [v0.2.2](versions/v0.2.2/README.md) · [试运行说明](docs/rsi-harness-experiment-record-0.2.2.md)
- [v0.2.3](versions/v0.2.3/README.md) · [试运行说明](docs/rsi-harness-experiment-record-0.2.3.md)
- [v0.2.4](versions/v0.2.4/README.md) · [试运行说明](docs/rsi-harness-experiment-record-0.2.4.md)

本仓库不包含训练与评测数据、检查点、运行产物或密钥。赛事提供的入口、SDK 与基线来源见各版本说明；源码版本与比赛提交的 Docker 镜像需一一对应。

## 复现前准备

本仓库公开队伍源码和对官方基线的改动。官方 SDK、入口模板和未修改的基线材料通过赛事指定渠道获取。
从[训练起点](https://rsi-index.115.zone/#baselines)下载并解压 `cpu-b-rul-20261110-v1`，另下载[官方 SDK 1.0.4](https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.4.tar.gz)。
在仓库根目录运行以下命令（替换两个路径；切换版本时改 `--version`）：

```sh
python prepare_build.py --version v0.3.0 --baseline /path/to/cpu-b-rul-20261110-v1 --sdk /path/to/contest-harness-sdk-1.0.4.tar.gz
```

脚本核对原始文件，并恢复与发行源码包逐字节相同的构建输入。然后在对应版本目录执行其 README 的 Docker 构建命令。源码包使用官方基础镜像和依赖；不同网络或 Docker 环境可能改变构建镜像摘要。
