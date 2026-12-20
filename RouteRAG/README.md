# RouteRAG

模型可以直接回答，也可以选择文本检索、知识图谱检索或同时使用两者。训练分两个阶段，先学习答对问题，再在答对的前提下考虑检索耗时。

## 与原作者实现的对比

对照[上游建库说明](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/README.md)、[路由与检索代码](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/routerag/RouteRAG.py)、[训练脚本](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/train/train_grpo_grag_two_stages.sh)和[奖励实现](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/train/verl/trainer/main_ppo_two_stages.py)。

| 环节 | 原作者示例 | 本实验 |
|---|---|---|
| 检索库 | 从问答语料建立文本索引和知识图谱，上游列举 Llama 系列模型用于抽取 | 每个图的全部节点文本分别建库，使用 Qwen3.5-4B 抽取实体与关系，E5-base-v2 编码文本。图检索查询抽取生成的知识图谱，不直接查询原图邻接表 |
| 训练任务 | Qwen2.5-7B-Instruct 学习多轮问答，采用 verl 和检索服务 | 从五个图的训练节点生成分类问题，用 Qwen3.5-4B、PEFT 和本地检索接口训练一个 LoRA 适配器 |
| 训练规模 | 每批 256 题，更新小批量 128 条轨迹，共 40 步，第 20 步后切换奖励 | 每批 32 题，更新小批量 8 题（40 条轨迹）。3,785 题遍历 1 次，共 119 个采样批次，第 60 批后切换奖励 |
| 交互与长度 | 最多 4 次交互后可再生成一次、每题 5 条轨迹、每次检索 3 条，`max_response_length=500` | 保留轮数、轨迹数和检索条数，每轮输出上限改为 2,048 个 token，关闭原生思考 |

## 实验设置

- **索引**　[抽取程序](extract.py)按[提示模板](prompts.json)执行实体识别和三元组抽取。每批最多 96 条，首次温度为 0，解析失败后以温度 0.3、top-p 0.9、top-k 50 重试。三元组连续两次因长度截断且无法恢复时记为空。抽取记录和索引独立保存。
- **路由**　`[passage]` 表示向量检索，`[graph]` 表示知识图谱检索。未指定通道时默认使用文本检索。两路同时使用时按倒数排名融合，常数为 60，去重后训练最多返回 3 篇文档，评测最多返回 5 篇文档。每轮保留至多 4,096 个输入 token，超长时保留末尾。训练时每条检索结果反馈最多保留前 500 个 token。
- **训练参数**　上游示例种子为 42，本实验统一为 43。采样温度 1.0，top-p 0.95，LoRA 秩 16、alpha 32、dropout 0。采用 GRPO，AdamW 目标学习率 `1e-6`，按作者脚本在整个训练期线性预热，每个采样批结束后调整一次。KL 系数和熵系数均为 0.001，策略比率裁剪范围为 0.8 至 1.2。每题按 5 条轨迹的样本标准差归一化优势。每 8 条轨迹内按有效生成 token 求平均，再对各组取平均。
- **训练窗口**　按[作者的序列拼接方式](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/train/routerag/llm_agent/generation.py#L147-L168)，训练打分保留初始提示末尾 2,048 个 token 和交互记录开头 4,096 个 token。反馈占用上下文，但不计入损失。超出训练窗口的答案不计分。
- **奖励**　第 1 至 60 批答对得 1，答错得 0。第 61 至 119 批将每条轨迹的检索耗时按当批第 95 百分位缩放，最高为 0.5。正确答案的奖励为 `1 + 批内平均缩放耗时 − 本条缩放耗时`，错误答案仍为 0。此项受运行硬件与负载影响。
- **训练交互**　按[作者的训练循环](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/train/routerag/llm_agent/generation.py#L237-L315)，检索和无效动作均消耗一次交互。无效动作返回格式提示，检索返回文档。4 次交互后仍未提交答案时，再生成一次，此时不再执行检索。提交答案即结束，类别错误或不在候选表内均得 0 分。
- **评测**　按[作者的 deepqa](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/routerag/RouteRAG.py#L724-L907)使用最终适配器贪心解码。先对问题做初始检索，结果留作备用。采用上游 [BaseConfig 默认值](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/routerag/utils/config_utils.py#L208-L215)，允许 1 次交互，取 5 篇。若交互后仍未提交答案，用初始文档和原问题直接问答一次。分类适配将问答目标换成候选类别，忽略大小写后须完全匹配。已提交的错误答案不再尝试。
- **并行与计时**　同一题的 5 条轨迹按轮并行生成，分别处理停止条件、检索、奖励和损失。设置 `ROUTERAG_GENERATION_BATCH=1` 可串行运行。改变并行度会改变采样随机数的使用顺序，运行中固定该值。训练按每条请求实际用时计检索成本。仅评测时使用向量化的图节点权重计算，保持排名算法、文档范围和融合规则。

## 复现

完成[环境配置和数据预处理](../README.md#环境与数据)后，在仓库根目录运行。

```bash
GPU=0 ./run.sh routerag
```

入口依次执行[训练样本构建](prepare.py)、[全图抽取](extract.py)和[建库与运行](run.py)。[策略训练](route_policy.py)与[评测](retrieval.py)在本方法目录内完成。`runs/routerag/inputs/route_train.parquet` 存放训练问题，`runs/routerag/final-adapter/` 存放训练后的权重，`runs/routerag/result.json` 存放测试准确率。

## 复用已有索引

将索引根目录指向包含五个数据集子目录的可信本地目录，训练输出另存。程序检查文档数、逐条文本、向量文件元数据和图文件，检查失败时停止。此模式跳过抽取和建库，不读取索引目录中的训练权重和预测。

```bash
ROUTERAG_INDEX_ROOT=/path/to/routerag \
ROUTERAG_RUN_DIR="$PWD/runs/route-policy" \
GPU=0 ./run.sh routerag
```

运行目录保存协议和批量设置。每批的 `timing-*.json` 以秒记录加载、生成、采样策略对数概率计算、检索、更新及总耗时。可在方法目录执行 `python3 -m unittest test_route` 检查交互规则。

## 可选的并行采样

前 60 批只用分类正确性计算奖励。主进程写完当前批的前 4 题后，可在同一环境、相同索引和输出目录下另开一张卡，执行 `GPU=1 ./run.sh routerag-sample`。使用默认的每组 5 条轨迹。辅助进程先用已保存的检索结果回放第 4 题，核对生成内容和对数概率，再从批尾处理已有完整索引的 PubMed 和 ogbn-products 题目。每次只处理当前批。主进程按原顺序汇总轨迹，独立计算奖励并更新参数。后续批次的奖励包含检索耗时，关闭辅助采样。
