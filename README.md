# 基于大语言模型的文本属性图节点分类

本项目在五个文本属性图上比较七种图推理与检索增强方法。给定目标节点的文本和候选类别，模型可以按各自的方法查询图结构、检索相关文档或利用训练节点学习推理策略，最终预测一个类别。所有方法使用 Qwen3.5-4B 和相同的训练、测试节点划分。

## 实验结果

下表报告五个数据集上的节点分类准确率（%）。各方法使用相同的测试节点，每个数据集 5,000 个，共 25,000 个。整体准确率按全部测试节点计算，未能解析出有效类别的预测计错。每列最高值以粗体标出。

| 方法 | Amazon-Computers | Amazon-Photo | OGBN-Products | OGBN-Arxiv | PubMed | 整体 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B（直接分类） | 53.26 | 40.96 | 63.64 | 21.88 | 88.90 | 53.728 |
| [Graph-CoT](Graph-CoT/README.md) | 51.90 | 41.86 | 57.86 | 20.42 | 71.68 | 48.744 |
| [Search-R1](Search-R1/README.md) | 56.00 | 53.04 | 65.32 | **36.92** | **91.08** | 60.472 |
| [Search-o1](Search-o1/README.md) | 55.18 | 55.48 | 63.82 | 23.94 | 84.12 | 56.508 |
| [HippoRAG2](HippoRAG2/README.md) | 57.14 | 55.16 | 65.76 | 20.44 | 88.94 | 57.488 |
| [TRN-R1-Zero](TRN-R1-Zero/README.md) | **68.16** | **61.56** | **69.14** | 24.78 | 84.28 | **61.584** |

直接分类基线仅使用目标节点文本和候选类别，关闭原生思考，最多生成 32 个 token。Graph-CoT、Search-o1、HippoRAG2 和 TRN-R1-Zero 均关闭原生思考。TRN-R1-Zero 使用双向图训练得到的最终权重，25,000 个测试节点中有 15,396 个分类正确。

表中 Graph-CoT 的成绩来自每步合并生成推理和动作、上限 160 个 token 的评测。Search-R1 的成绩来自开启原生思考、含回答在内最多生成两次的训练和评测。下文列出的分步 Graph-CoT 和关闭原生思考的 Search-R1 尚无对应成绩。

## 方法与实验设置

各方法的 README 对照原作者发布的代码与示例脚本，列出本次改动、参数和复现命令。生成上限指每次模型调用最多生成的 token 数。

| 方法 | 本次任务适配 | 训练标签的用途 | 主要设置 | 原生思考 | 生成上限 |
|---|---|---|---|---|---:|
| [Graph-CoT](Graph-CoT/README.md) | 用图工具查询目标节点，分别生成推理和动作 | 每个图取 1 个节点作示例 | 最多 10 步，文本检索取 1 个节点 | 关 | 2,048 |
| [Search-R1](Search-R1/README.md) | 在当前图的节点文本库中搜索，按类别匹配计算奖励 | GRPO 训练 | 每题 5 条轨迹，最多 2 轮交互后可再回答一次，每次检索取 3 篇 | 关 | 2,048 |
| [Search-o1](Search-o1/README.md) | 用节点语料替代网页，将检索结果提炼后写回推理过程 | 无需标签训练 | 最多 10 轮、5 次搜索，每次取 10 篇 | 关 | 2,048 |
| [TRN-R1-Zero](TRN-R1-Zero/README.md) | 混合五个图的训练节点，输入目标和一跳邻居文本 | GRPO 训练，按邻居增益加权 | 每节点 1 份训练提示，最多 3 个邻居，每题 8 条轨迹 | 关 | 2,048 |
| [Graph Counselor](Graph-Counselor/README.md) | 用同一个模型承担规划、执行、评判与反思 | 无需标签训练 | 每次尝试最多 10 步，最多反思 2 次 | 关 | 2,048 |
| [HippoRAG2](HippoRAG2/README.md) | 从节点文本构建知识图谱，检索文档辅助分类 | 无需标签训练 | 每题取 5 篇文档，贪心解码 | 关 | 2,048 |
| [RouteRAG](RouteRAG/README.md) | 学习在文本和知识图谱之间选择检索方式 | 两阶段 GRPO 训练 | 训练每题 5 条轨迹，最多 4 次交互后可再生成一次，每次取 3 篇 | 关 | 2,048 |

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

## 数据划分与评价

每个数据集使用种子 43 进行无放回抽样。训练集大小取节点数的 1% 并向下取整，从其余节点中抽取 5,000 个测试节点。实验不另设验证集。

| 数据集 | 节点数 | 训练节点 | 测试节点 |
|---|---:|---:|---:|
| Amazon-Computers | 87,229 | 872 | 5,000 |
| Amazon-Photo | 48,362 | 483 | 5,000 |
| OGBN-Products | 54,025 | 540 | 5,000 |
| OGBN-Arxiv | 169,343 | 1,693 | 5,000 |
| PubMed | 19,717 | 197 | 5,000 |
| 合计 | 378,676 | 3,785 | 25,000 |

**信息范围**　采用直推式节点分类设置。每个图仅使用 1% 节点的标签进行监督。检索库可以包含测试节点的文本，原图查询可以访问测试节点的邻接关系。测试节点的真实类别不作为模型输入、检索内容或训练奖励。

**训练与推理**　Search-R1、TRN-R1-Zero 和 RouteRAG 各自从 Qwen3.5-4B 开始训练，将 3,785 个训练节点遍历一遍，每批 32 题，共 119 个采样批次。三者使用独立的 LoRA 权重，秩为 16，alpha 为 32，学习率为 `1e-6`，KL 系数为 0.001，评测使用各自的最终权重。关闭原生思考时仍保留方法提示词要求的显式推理步骤。

**评价指标**　每个数据集的准确率为正确预测数除以 5,000，整体准确率为全部正确预测数除以 25,000。各方法按自己的输出格式解析类别，无法解析的预测计错。类别名称、编号和答案标签的具体匹配规则见各方法的 README。

## 运行实验

完成数据准备后，按需选择方法。下列命令均从仓库根目录执行。`GPU` 指定主卡，`ROLLOUT_GPU` 指定训练期间生成轨迹的另一张卡，`PORT` 指定本地推理服务端口。

### Graph-CoT 与 Graph Counselor

```bash
GPU=0 ./run.sh graph-cot
GPU=0 ./run.sh graph-counselor
```

Graph-CoT 按每个数据集 250 个节点分块评测。可用 `python3 Graph-CoT/score.py runs/graph_cot_steps` 重新汇总预测。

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

TRN-R1-Zero 的训练提示使用种子 1024 构建，训练种子为 43。评测时同一张 GPU 上运行两个推理进程，每个进程每组处理 4 个节点。

### Search-o1

程序依次处理两个分片，核对节点覆盖范围后合并预测。

```bash
GPU=0 ./run.sh search-o1
```

### HippoRAG2 与 RouteRAG

任选一条命令即可独立运行对应方法。每条命令从节点语料抽取实体和关系，并在本方法的输出目录内建立索引。RouteRAG 还会生成策略训练样本并训练检索策略。已有完整索引时，可按[索引复用说明](RouteRAG/README.md#复用已有索引)跳过抽取和建库。

```bash
GPU=0 ./run.sh hipporag2
GPU=0 ./run.sh routerag
```

## 评测输出

| 方法 | 结果路径 |
|---|---|
| Graph-CoT | `runs/graph_cot_steps/pred_*.jsonl`，汇总准确率输出到终端 |
| Search-R1 | `runs/search_r1_off/eval_final/accuracy.json` |
| Search-o1 | `runs/search_o1/accuracy.json` |
| TRN-R1-Zero | `runs/trn-final/result.json` |
| Graph Counselor | `runs/graph-counselor/result.json` |
| HippoRAG2 | `runs/hipporag2/result.json` |
| RouteRAG | `runs/routerag/result.json` |

## 方法间的重叠

- [data/](data/) 统一生成原始节点编号、划分、文本语料和 E5 向量。Graph-CoT 和 Graph Counselor 读取相同的节点图。Search-R1、Search-o1、Graph-CoT 和 Graph Counselor 使用同一批文档向量，分别通过 FAISS 或 NumPy 检索。
- Search-R1 与 TRN-R1-Zero 各自包含 `grpo_utils.py`，分块计算生成序列的对数概率。两者的提示、奖励和训练权重各自独立。
- TRN-R1-Zero、Graph Counselor、HippoRAG2 与 RouteRAG 各自包含模型加载、预测存储和计分代码，以便独立运行。
- HippoRAG2 与 RouteRAG 从全图节点文本中抽取实体和关系，使用相同的 OpenIE 提示词和参数，批量上限为 96。对照实验复用了同一份抽取结果，两种方法分别建立索引。仓库提供独立入口，各自在 `runs/hipporag2/` 和 `runs/routerag/` 生成并保存抽取结果、索引和预测。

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
