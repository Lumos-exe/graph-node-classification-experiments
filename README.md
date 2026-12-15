# 图节点分类实验

七种方法在相同的五套图数据上使用 Qwen3.5-4B。每种方法保留一条主流程，统一从仓库根目录执行 `./run.sh`。训练、检索和评分代码来自实际运行目录，运行入口改成了本地相对路径和显式选卡。原始文件摘要见 [来源清单](docs/source-sha256.txt)。

| 方法 | 入口 | 验证范围 |
|---|---|---|
| [Graph-CoT](graph_cot/evaluate.py) | `graph-cot` | 完整评测，按分块预测汇总 |
| [Search-R1](search_r1/train.py) | `search-r1-train` → `search-r1-eval` | 完整训练与最终权重评测 |
| [Search-o1](search_o1/runner.py) | `search-o1` | 两个分片及合并已核验 |
| [TRN-R1-Zero](trn/train.py) | `trn-data` → `trn-train` → `trn-eval` | 完整训练与最终权重评测 |
| [Graph Counselor](graph_methods/counselor.py) | `graph-counselor` | 已进入测试，未完成 |
| [HippoRAG2](graph_methods/retrieval.py) | `openie` → `hipporag2` | 已完成共享抽取并进入测试 |
| [RouteRAG](graph_methods/route_policy.py) | `openie` → `routerag` | 已进入策略训练，未完成 |

## 1. 准备环境

在 Linux、Python 3.11 和 NVIDIA GPU 环境运行。先用标准库检查抽样结果，随后在虚拟环境中安装依赖。两个文件分别记录实际运行环境的主要包版本，不包含驱动、下载凭据或完整的间接依赖。请使用与 CUDA 匹配的 PyTorch 软件源。

```bash
./run.sh check
python3.11 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r environments/main.txt
```

主环境使用 PyTorch 2.11.0、Transformers 5.9.0、vLLM 0.24.0。Search-o1 在独立环境中运行，详见下文。训练需要两张可用 GPU，评测及数据准备可单卡运行。默认 GPU 编号为 0 和 1，按实际可用资源覆盖。请先确认所选卡的显存和端口可用。

## 2. 放置输入

仓库不含模型、数据、训练权重、预测及索引。请使用与实验相同的本地数据包，保留原始行序。运行脚本离线加载模型。

```text
models/
  Qwen3.5-4B/
  e5-base-v2/
  all-MiniLM-L6-v2/                 # TRN 难度计算
data/
  TAG-dataset-all_text.zip          # 固定划分用的原包
  data_raw/                         # 同一压缩包解压后的内容
    amazon-computers/
    amazon-photo/
    ogbn-products/
    ogbn_arxiv/
    PubMed_orig/
  reference/ogbn_arxiv_titleabs.tsv.gz
```

arXiv 参考文件按 tar.gz 容器读取，通过论文 ID 对齐标题和摘要。电商节点使用 summary，缺失时使用 original。预处理根据语料行号构建向量索引，并把同一组向量保存为 Search-o1 的 NumPy 输入。

```bash
GPU=0 ./run.sh prepare
```

准备完成后，`data/new-splits/` 存放抽样结果，`datasets/` 存放各方法的输入，`vectors/` 存放向量，`runs/` 存放运行状态和输出。不要将不同输入、权重或环境的输出合并到同一目录。

## 3. 运行方法

按需选择下列命令。TRN 和 Search-R1 分别从基础权重开始训练，只评测各自的最终适配器。

```bash
GPU=0 ./run.sh graph-cot

GPU=0 ROLLOUT_GPU=1 PORT=18438 ./run.sh search-r1-train
GPU=0 PORT=18439 ./run.sh search-r1-eval

GPU=0 ./run.sh trn-data
GPU=0 ROLLOUT_GPU=1 PORT=18438 ./run.sh trn-train
GPU=0 ./run.sh trn-eval

GPU=0 ./run.sh graph-counselor

# 两种检索方法共同使用这次抽取的实体和关系
GPU=0 ./run.sh openie
GPU=0 ./run.sh hipporag2
GPU=0 ./run.sh routerag
```

Search-o1 复用主环境生成的数据与向量。另开终端进入仓库，使用双卡机对应的 Python 环境。若本地默认软件源不提供 cu124 构建，先从匹配的 PyTorch 软件源安装对应构建。

```bash
python3.11 -m venv .venv-o1
source .venv-o1/bin/activate
python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r environments/search-o1.txt
GPU=0 ./run.sh search-o1
```

Search-o1 保留两组分片、种子和逐组采样逻辑，入口按顺序跑完两个分片再合并。TRN 评测使用同卡双进程，每个进程固定四条输入。脚本不会跨机器分发任务。

## 4. 核验

五套图分别用种子 43 抽取节点总数向下取整的 1% 作为训练集，再从其余节点中抽 5,000 个测试节点。共 3,785 个训练节点、25,000 个测试节点，无验证集。测试标签仅用于核验和计分，缺少有效分类的记录按错误计入分母。

| 数据集 | 图节点 | 训练 | 测试 |
|---|---:|---:|---:|
| Amazon-Computers | 87,229 | 872 | 5,000 |
| Amazon-Photo | 48,362 | 483 | 5,000 |
| OGBN-Products | 54,025 | 540 | 5,000 |
| OGBN-Arxiv | 169,343 | 1,693 | 5,000 |
| PubMed | 19,717 | 197 | 5,000 |

`./run.sh check` 重新计算五份划分的 SHA-256。`python3 prepare/check.py --files --prompts` 进一步核对实际文件及 TRN 全部训练提示。结果位置、方法参数和验证边界见 [复现说明](docs/reproduction.md)。
