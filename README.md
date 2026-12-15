# 基于大语言模型的文本属性图节点分类

本项目在五个文本属性图上比较七种图推理与检索增强方法。给定目标节点的文本和候选类别，模型可以按各自的方法查询图结构、检索相关文档或利用训练节点学习推理策略，最终预测一个类别。所有方法使用 Qwen3.5-4B 和相同的训练、测试节点划分。

## 方法

每个目录包含一种方法的实现。下表列出面向节点分类任务的主要设置及结果位置，路径均相对于 `runs/`。

| 方法 | 主要设置 | 评测结果 |
|---|---|---|
| [Graph-CoT](Graph-CoT/) | 在图上交替推理和调用工具，最多交互 10 步 | `graph_cot/pred_*.jsonl`，汇总分数输出到终端 |
| [Search-R1](Search-R1/) | GRPO 训练，每题采样 5 条轨迹，最多 2 轮，每次检索 3 篇文档 | `search_r1/eval_final/accuracy.json` |
| [Search-o1](Search-o1/) | 交替生成搜索请求与阅读检索结果，最多 10 轮、5 次搜索，每次取 10 篇文档 | `search_o1/accuracy.json` |
| [TRN-R1-Zero](TRN-R1-Zero/) | 每个训练节点最多采样 3 个邻居，每题采样 8 条轨迹，按样本难度加权奖励 | `trn-final/result.json` |
| [Graph Counselor](Graph-Counselor/) | 通过规划、工具调用、评判与反思完成图探索 | `graph-counselor/result.json` |
| [HippoRAG2](HippoRAG2/) | 从节点文本构建知识图谱，检索 5 篇文档作为分类依据 | `hipporag2/result.json` |
| [RouteRAG](RouteRAG/) | 分两阶段训练文本与图检索策略，每题采样 5 条轨迹，最多 4 轮，每次检索 3 条结果 | `routerag/result.json` |

## 环境与数据

由于服务器配置不同，实验采用了以下两套软件环境，均使用 Linux、Python 3.11 和支持 BF16 的 NVIDIA GPU。

| 服务器 | PyTorch | Transformers | NumPy | Triton | 依赖清单 |
|---|---|---|---|---|---|
| 四卡服务器 | 2.11.0 | 5.9.0 | 2.3.5 | 3.6.0 | [requirements.txt](requirements.txt) |
| 双卡服务器 | 2.6.0+cu124 | 5.23.0 | 2.2.6 | 3.2.0 | [requirements-cu124.txt](requirements-cu124.txt) |

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# 四卡服务器环境
python3 -m pip install -r requirements.txt

# 双卡服务器环境改用以下命令
# python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-cu124.txt
```

按[数据准备说明](data/README.md)放置原始数据和模型文件。在仓库根目录运行以下命令，生成固定划分、节点文本、图结构和向量索引。

```bash
./run.sh check
GPU=0 ./run.sh prepare
```

## 实验设置

每个数据集使用种子 43 进行无放回抽样。训练集大小取节点数的 1% 并向下取整，从其余节点中抽取 5,000 个测试节点。实验不另设验证集。

| 数据集 | 节点数 | 训练节点 | 测试节点 |
|---|---:|---:|---:|
| Amazon-Computers | 87,229 | 872 | 5,000 |
| Amazon-Photo | 48,362 | 483 | 5,000 |
| OGBN-Products | 54,025 | 540 | 5,000 |
| OGBN-Arxiv | 169,343 | 1,693 | 5,000 |
| PubMed | 19,717 | 197 | 5,000 |
| 合计 | 378,676 | 3,785 | 25,000 |

- **信息范围**　采用直推式节点分类设置。训练标签限于训练节点。全图节点文本和图结构可用于构建索引或查询邻居，具体访问方式由各方法决定。测试标签仅用于校验和评分。
- **生成设置**　Search-R1 开启模型原生思考，其余方法关闭。方法提示词中的显式推理步骤保留。Graph-CoT 每步最多生成 160 个 token，其余方法单次生成上限为 2,048 个 token。
- **评价指标**　准确率为预测正确的节点数除以测试节点总数。无法解析为有效类别的预测计为错误。每个数据集单独计分，总体准确率按全部 25,000 个测试节点计算。

## 运行实验

完成数据准备后，按需选择方法。下列命令均从仓库根目录执行。`GPU` 指定主卡，`ROLLOUT_GPU` 指定训练期间生成轨迹的另一张卡，`PORT` 指定本地推理服务端口。

### Graph-CoT 与 Graph Counselor

```bash
GPU=0 ./run.sh graph-cot
GPU=0 ./run.sh graph-counselor
```

Graph-CoT 按每个数据集 250 个节点分块评测。可用 `python3 Graph-CoT/score.py runs/graph_cot` 重新汇总预测。

### Search-R1

```bash
GPU=0 ROLLOUT_GPU=1 PORT=18438 ./run.sh search-r1-train
GPU=0 PORT=18439 ./run.sh search-r1-eval
```

### TRN-R1-Zero

```bash
GPU=0 ./run.sh trn-data
GPU=0 ROLLOUT_GPU=1 PORT=18438 ./run.sh trn-train
GPU=0 ./run.sh trn-eval
```

Search-R1 和 TRN-R1-Zero 分别从基础权重训练，每批 32 个问题，使用最终 LoRA 权重评测。TRN-R1-Zero 的训练提示使用种子 1024 构建，训练种子为 43。评测时同一张 GPU 上运行两个推理进程，每个进程每组处理 4 个节点。

### Search-o1

程序依次处理两个分片，核对节点覆盖范围后合并预测。

```bash
GPU=0 ./run.sh search-o1
```

### HippoRAG2 与 RouteRAG

任选一条命令即可独立运行对应方法。每条命令从节点语料抽取实体和关系，并在本方法的输出目录内建立索引。RouteRAG 还会生成策略训练样本并训练检索策略。

```bash
GPU=0 ./run.sh hipporag2
GPU=0 ./run.sh routerag
```

## 方法间的重叠

- [data/](data/) 统一生成原始节点编号、划分、文本语料和 E5 向量。Graph-CoT 和 Graph Counselor 读取相同的节点图。Search-R1、Search-o1、Graph-CoT 和 Graph Counselor 使用同一批文档向量，分别通过 FAISS 或 NumPy 检索。
- Search-R1 与 TRN-R1-Zero 各自包含 `grpo_utils.py`，使用相同的分块算法计算生成序列的对数概率。两者的提示、奖励和训练权重各自独立。
- TRN-R1-Zero、Graph Counselor、HippoRAG2 与 RouteRAG 各自包含模型加载、预测存储和计分代码，以便独立运行。
- HippoRAG2 与 RouteRAG 采用相同的 OpenIE 提示词和抽取参数，批量上限为 96。两者分别在 `runs/hipporag2/` 和 `runs/routerag/` 保存抽取记录、索引和预测。运行两种方法会分别执行一次全图抽取，需要为两份缓存预留磁盘空间。

## 参考文献

| 论文 | 上游实现 |
|---|---|
| [Graph Chain-of-Thought: Augmenting Large Language Models by Reasoning on Graphs](https://aclanthology.org/2024.findings-acl.11/) | [Graph-CoT](https://github.com/PeterGriffinJin/Graph-CoT) |
| [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516) | [Search-R1](https://github.com/PeterGriffinJin/Search-R1) |
| [Search-o1: Agentic Search-Enhanced Large Reasoning Models](https://aclanthology.org/2025.emnlp-main.276/) | [Search-o1](https://github.com/RUC-NLPIR/Search-o1) |
| [TRN-R1-Zero: Text-rich Network Reasoning via LLMs with Reinforcement Learning Only](https://aclanthology.org/2026.acl-long.823/) | [TRN-R1-Zero](https://github.com/superallen13/TRN-R1-Zero) |
| [Graph Counselor: Adaptive Graph Exploration via Multi-Agent Synergy](https://arxiv.org/abs/2506.03939) | [Graph Counselor](https://github.com/gjq100/Graph-Counselor) |
| [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models](https://arxiv.org/abs/2502.14802) | [HippoRAG2](https://github.com/OSU-NLP-Group/HippoRAG) |
| [RouteRAG: Efficient Retrieval-Augmented Generation from Text and Graph via Reinforcement Learning](https://aclanthology.org/2026.findings-acl.1502/) | [RouteRAG](https://github.com/YucanGuo/RouteRAG) |

相关上游项目的许可文件见 [licenses/](licenses/)。
