# 智训引擎：Harness v0.2.4

覆盖 A 气体识别、B 轴承剩余寿命、C 发动机剩余寿命。代码从平台挂载的父检查点续训，保留权重、Adam 状态、归一化参数和累计步数。容器使用 CPU；大模型经官方 SDK，由平台调用 PyTRiO。

每轮依次读平台历史和持久实验记录，请大模型从有限的学习率、轮数和批大小组合中选择一到两种；在公开训练集上续训，在验证集上比较；上传本地表现较好的候选，再结合平台验证结果让模型决定是否采用。主指标无改善时保留父检查点。大模型返回格式异常时使用有记录的确定性备选策略，不执行回复中生成的任意命令。

以 v0.2.0 为对照，固定两次最多 768 Token，候选与续训方式不变。只修改 B 的候选排序与采用底线。公开验证的一根长轴承占 90.2% 的行，早期优化曾改善汇总 RMSE，却让两根短轴承退步。保留普通续训；对公开验证中真实剩余寿命不超过 250 分钟的样本单独计算 RMSE。该层至少有 16 条时，不采用使其 RMSE 恶化超过 2% 的候选。标签只用于验证，预测不使用标签、样本 ID 或轴承元数据。该层是生命周期阶段的代理，不等同于按整根轴承验证。

## 构建及离线复现

在此目录执行：

```sh
docker build --platform linux/amd64 --provenance=false --sbom=false -t rsi-harness:0.2.4 .
docker run --rm --network none rsi-harness:0.2.4
docker save --platform linux/amd64 -o rsi-harness-0.2.4.tar rsi-harness:0.2.4
```

交付镜像采用的 Docker Official Python 基础镜像是 `python:3.11-slim-bookworm@sha256:0f6686ddd2ccdb042d2b5b15f1cc6f015b2fdf5dc159fcccd9d4ad9d70904898`（Linux/amd64）；需要固定基底重建时通过 `--build-arg PYTHON_IMAGE=...` 指定。镜像安装 NumPy 1.26.4 和官方 SDK 1.0.4。

从赛事站下载 A、B、C 官方训练包，按原 ZIP 文件名分别解压到同一父目录。在 Docker 主机上用模拟宿主跑三题各 10 轮：

```sh
python3 offline_host.py --image rsi-harness:0.2.4 \
  --baselines /path/to/unpacked-baselines --rounds 10 --output /path/to/new-output
```

也可用本地 Python 安装 NumPy 1.26.4，传入 `--sdk` 指向解压后的 SDK 来跑。离线脚本模拟宿主和大模型回执，真实执行续训、检查点传输及独立预测；结果均来自公开验证数据。脚本和容器不含训练数据、预训练权重、隐藏数据或密钥。

用 `--datasets A B --rounds 3 --scenario shift-and-faults` 可额外验证：模型回复空白或被截断、候选指标缺失、验证投影切换时保留了旧阶段的宿主分数。新版本比较当前同一份验证集上的两个指标；实验只在数据、父模型、代码、参数、种子完全相同时去重。

## 上平台前

使用[作品提交页](https://rsi-index.115.zone/#submissions)允许的 PyTRiO 基础模型，密钥只填平台的密钥字段。按赛题规则另备源码仓库、实验记录、技术报告、演示视频及来源声明。Docker 镜像归档用于提交测试；平台跑通之前不应当把离线结果当作正式赛事成绩。

## 来源

- 赛事方提供的 [Harness SDK 1.0.4](https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.4.tar.gz)，官方入口模板与 SDK 压缩包随工程附带。
- [赛事方训练起点](https://rsi-index.115.zone/#baselines) 中 B 包的 NumPy 基线代码及 A/B/C 配置。保留模型、训练算法和特征顺序，缓存原有等价的特征路径编码。三个官方数据集的来源和标签定义见各训练包中的 TASK.md。
- `contest_submission.py` 和 `offline_host.py` 为本队工程代码。
