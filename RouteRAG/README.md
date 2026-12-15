# RouteRAG

模型可以直接回答，也可以选择文本检索、知识图谱检索或同时使用两者。训练分两个阶段，先学习答对问题，再在答对的前提下考虑检索耗时。

## 与原作者实现的对比

对照[上游建库说明](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/README.md)、[路由与检索代码](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/routerag/RouteRAG.py)、[训练脚本](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/train/train_grpo_grag_two_stages.sh)和[奖励实现](https://github.com/YucanGuo/RouteRAG/blob/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f/train/verl/trainer/main_ppo_two_stages.py)。

| 环节 | 原作者示例 | 本实验 |
|---|---|---|
| 检索库 | 从问答语料建立文本索引和知识图谱，上游列举 Llama 系列模型用于抽取 | 每个图的全部节点文本分别建库，使用 Qwen3.5-4B 抽取实体与关系，E5-base-v2 编码文本。图检索查询抽取生成的知识图谱，不直接查询原图邻接表 |
| 训练任务 | Qwen2.5-7B-Instruct 学习多轮问答，采用 verl 和检索服务 | 从五个图的训练节点生成分类问题，用 Qwen3.5-4B、PEFT 和本地检索接口训练一个 LoRA 适配器 |
| 训练规模 | 每批 256 题，更新小批量 128 题，共 40 步，第 20 步后切换奖励 | 每批 32 题，更新小批量 8 题。3,785 题遍历 1 次，共 119 个采样批次，第 60 批后切换奖励 |
| 交互与长度 | 最多 4 轮、每题 5 条轨迹、每次检索 3 条，`max_response_length=500` | 保留轮数、轨迹数和检索条数，每轮输出上限改为 2,048 个 token，关闭原生思考 |

## 实验设置

- **索引**　[抽取程序](extract.py)按[提示模板](prompts.json)执行实体识别和三元组抽取。每批最多 96 条，首次温度为 0，解析失败后以温度 0.3、top-p 0.9、top-k 50 重试。三元组连续两次因长度截断且无法恢复时记为空。抽取记录和索引独立保存。
- **路由**　`[passage]` 表示向量检索，`[graph]` 表示知识图谱检索。未指定通道时默认使用文本检索。两路同时使用时按倒数排名融合，常数为 60，去重后最多返回 3 篇文档。每轮保留至多 4,096 个输入 token，超长时取首尾各半。
- **训练参数**　种子 43，采样温度 1.0，LoRA 秩 16、alpha 32、dropout 0。采用 GRPO，AdamW 学习率 `1e-6`，KL 系数 0.001，裁剪范围 0.8 至 1.2。损失只计算模型生成部分。
- **奖励**　第 1 至 60 批答对得 1，答错得 0。第 61 至 119 批将每条轨迹的检索耗时按当批第 95 百分位缩放，最高为 0.5。正确答案的奖励为 `1 + 批内平均缩放耗时 − 本条缩放耗时`，错误答案仍为 0。此项受运行硬件与负载影响。
- **评测**　使用最终适配器贪心解码。解析答案动作中的 `<answer>类别名</answer>`，忽略大小写后须与候选项完全一致。缺少有效动作、类别不合法或达到轮数上限仍未作答均计错。

## 复现

完成[环境配置和数据预处理](../README.md#环境与数据)后，在仓库根目录运行。

```bash
GPU=0 ./run.sh routerag
```

入口依次执行[训练样本构建](prepare.py)、[全图抽取](extract.py)和[建库与运行](run.py)。[策略训练](route_policy.py)与[评测](retrieval.py)在本方法目录内完成。`runs/routerag/inputs/route_train.parquet` 存放训练问题，`runs/routerag/final-adapter/` 存放训练后的权重，`runs/routerag/result.json` 存放测试准确率。
