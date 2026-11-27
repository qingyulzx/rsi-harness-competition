# 智训引擎：Harness v0.4.2（轴承保守路线）

覆盖 A 气体识别、B 轴承剩余寿命、C 发动机剩余寿命。代码从平台挂载的父检查点续训，保留权重、Adam 状态、归一化参数和累计步数。容器使用 CPU；大模型经官方 SDK，由平台调用 PyTRiO。

本版只替换轴承 B 的策略：使用 v0.2.0 的候选菜单、原始平方损失和训练后决策。A、C 保持 v0.4.1 的单候选策略，C 保留同投影 NASA 底线。每轮都延续平台挂载的父检查点；从训练后的候选中选择是否更新。所有梯度只使用公开训练数据。

A、C 保持 512/256 的两次输出预算并关闭额外推理；B 保持旧版的 768/768 预算。该对照验证能否保住 A、C 的精简流程，同时避免 B 首轮加权方案对短寿命轴承的退步。它不假定三题策略互相提升。

## 构建及离线复现

在此目录执行：

```sh
docker build --platform linux/amd64 --provenance=false --sbom=false -t rsi-harness:0.4.2 .
docker run --rm --network none rsi-harness:0.4.2
docker save --platform linux/amd64 -o rsi-harness-0.4.2.tar rsi-harness:0.4.2
```

交付镜像采用的 Docker Official Python 基础镜像是 `python:3.11-slim-bookworm@sha256:0f6686ddd2ccdb042d2b5b15f1cc6f015b2fdf5dc159fcccd9d4ad9d70904898`（Linux/amd64）；需要固定基底重建时通过 `--build-arg PYTHON_IMAGE=...` 指定。镜像安装 NumPy 1.26.4 和官方 SDK 1.0.4。

从赛事站下载 A、B、C 官方训练包，按原 ZIP 文件名分别解压到同一父目录。在 Docker 主机上用模拟宿主跑三题各 10 轮：

```sh
python3 offline_host.py --image rsi-harness:0.4.2 \
  --baselines /path/to/unpacked-baselines --rounds 10 --output /path/to/new-output
```

也可用本地 Python 安装 NumPy 1.26.4，传入 `--sdk` 指向解压后的 SDK 来跑。离线脚本模拟宿主和大模型回执，真实执行续训、检查点传输及独立预测；结果均来自公开验证数据。脚本和容器不含训练数据、预训练权重、隐藏数据或密钥。

用 `--rounds 3 --scenario shift-and-faults --host-output-tokens 768` 可验证截断、越界实验、无效选择、缺失候选指标，以及验证投影更换但宿主当前分数仍在旧阶段的情形。实验按数据、父模型、代码、参数和种子去重。模拟宿主的回复不代表赛事基座模型表现。

## 上平台前

使用[作品提交页](https://rsi-index.115.zone/#submissions)允许的 PyTRiO 基础模型，密钥只填平台的密钥字段。按赛题规则另备源码仓库、实验记录、技术报告、演示视频及来源声明。Docker 镜像归档用于提交测试；平台跑通之前不应当把离线结果当作正式赛事成绩。

## 来源

- 赛事方提供的 [Harness SDK 1.0.4](https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.4.tar.gz)，官方入口模板与 SDK 压缩包随工程附带。
- [赛事方训练起点](https://rsi-index.115.zone/#baselines) 中 B 包的 NumPy 基线代码及 A/B/C 配置。保留模型结构、Adam 与特征顺序；追加可选的损失函数和验证诊断。三个官方数据集的来源和标签定义见各训练包中的 TASK.md。
- `contest_submission.py`、`adaptive_policy.py` 和 `offline_host.py` 为本队工程代码。
