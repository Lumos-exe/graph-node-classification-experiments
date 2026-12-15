# 数据准备

所有命令从仓库根目录执行。原始数据、模型权重和生成的索引需在本地准备。请保留原始文件中的节点顺序，划分使用从 0 开始的行号作为节点 ID。

## 输入文件

将 `TAG-dataset-all_text.zip` 放在 `data/` 下，并将内容解压至 `data/data_raw/`。压缩包的顶层应直接包含五个数据集目录。[划分脚本](splits.py)读取压缩包，[预处理脚本](datasets_from_raw.py)读取解压后的文件。

```text
data/
├── TAG-dataset-all_text.zip
├── data_raw/
│   ├── amazon-computers/
│   ├── amazon-photo/
│   ├── ogbn-products/
│   ├── ogbn_arxiv/
│   └── PubMed_orig/
└── reference/
    └── ogbn_arxiv_titleabs.tsv.gz
models/
├── Qwen3.5-4B/
├── e5-base-v2/
└── all-MiniLM-L6-v2/
```

| 数据集 | 读取方式 |
|---|---|
| Amazon-Computers、Amazon-Photo、OGBN-Products | 读取 `category.json`、`node_texts.json` 和 `first_hop_indices.json`。优先使用 `summary`，缺失时使用 `original`。 |
| OGBN-Arxiv | 使用 `raw/` 中的节点标签和边，以及 `mapping/` 中的节点与论文 ID 映射、类别名称。参考文件 `ogbn_arxiv_titleabs.tsv.gz` 按 tar.gz 格式读取，内部成员名为 `titleabs.tsv`，按论文 ID 对齐标题与摘要。 |
| PubMed | 从 `data/Pubmed-Diabetes.NODE.paper.tab` 和 `data/Pubmed-Diabetes.DIRECTED.cites.tab` 读取标签及引用关系，通过 PMID 对齐 `pubmed.json` 中的标题与摘要。 |

各模型目录应包含可由 Transformers 在本地加载的完整模型和分词器文件。[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 用于生成，[e5-base-v2](https://huggingface.co/intfloat/e5-base-v2) 用于向量检索，[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 用于 TRN-R1-Zero 的训练样本难度计算。

## 生成实验输入

在[四卡服务器对应的软件环境](../README.md#环境与数据)中运行以下命令。第一条仅依赖 Python 标准库，检查固定随机种子生成的节点划分。第二条读取原始数据，生成并校验划分文件，随后构建各方法的输入和向量索引。

```bash
./run.sh check
GPU=0 ./run.sh prepare
```

| 输出路径 | 内容 |
|---|---|
| `data/new-splits/` | 每个数据集的训练、测试节点 ID |
| `datasets/common/` | 节点文本、类别名称、边和图元数据 |
| `datasets/graph_cot/` | 节点图、分类问题和训练示例 |
| `datasets/search_r1/` | 节点语料、问题、Parquet 文件及 FAISS 内积索引 |
| `datasets/trn/tags/` | 带文本、邻接关系和数据划分掩码的图对象 |
| `vectors/` | 与语料行号一一对应的 E5 向量 |

上述路径由预处理程序直接生成。路径中的方法名用于区分文件格式，读取这些文件无需先运行相应的分类实验。

用 `python3 data/check.py --files` 核对磁盘上的划分。完成 `./run.sh trn-data` 后，可用 `python3 data/check.py --files --prompts` 同时核对 3,785 条训练提示。
