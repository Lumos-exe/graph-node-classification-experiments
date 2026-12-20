# Graph Counselor

模型围绕同一个目标节点依次规划、推理和执行图操作。提交候选类别后，评判角色决定是否结束。若需要重试，反思角色给下一次尝试提出建议。各角色共享同一份模型权重，通过不同提示词区分职责。

## 与原作者实现的对比

对照[上游运行脚本](https://github.com/gjq100/Graph-Counselor/blob/114b24ef2f5add4b32428c5c755d86bce7456497/Graph-Counselor/scripts/run_Graph-Counselor.sh)、[规划与反思代码](https://github.com/gjq100/Graph-Counselor/blob/114b24ef2f5add4b32428c5c755d86bce7456497/Graph-Counselor/code/GraphAgent_Plan_Reflect_vllm.py)和[问答评分脚本](https://github.com/gjq100/Graph-Counselor/blob/114b24ef2f5add4b32428c5c755d86bce7456497/eval_Qwen.py)。

| 环节 | 原作者示例 | 本实验 |
|---|---|---|
| 模型分工 | 示例以 Qwen2.5-72B-Instruct 进行探索和反思，另用 Qwen2.5-7B-Instruct 评判 | 所有角色使用 Qwen3.5-4B，不额外训练 |
| 问题与示例 | 根据图的定义和问答示例规划工具操作 | 输入目标 ID 和候选类别。用虚构节点演示工具语法和类别提交方式 |
| 图接口 | 随具体图提供属性和关系类型，支持复合动作 | 统一读取 `text` 和无向 `connected` 关系，使用 E5 检索节点，支持嵌套检索和中间结果传递 |
| 评价 | 问答评测包含文本匹配指标和模型评分 | 评判角色只决定是否重试，最终分数由预测类别与真实类别计算 |

## 实验设置

- 沿用每次尝试最多 10 个交互步骤、最多反思 2 次的设置。因此每个节点最多尝试 3 次，合计最多 30 个交互步骤。每步分别调用模型生成 Plan、Thought、Action，三者各取一行。
- 关闭原生思考。规划、推理、动作和反思的温度为 0.7，评判温度为 0.3，top-p 为 0.9。单次最多生成 2,048 个 token，输入超过 14,336 个 token 时保留首尾各 7,168 个。节点采样种子为 43 加节点 ID。
- [角色提示](agent.py)保留当前尝试的操作与观察。在读到目标文本前提示先读取，随后列出本次已读节点。若再次读取同一文本，工具照常执行并计入步数，下一步提示模型考虑其他操作。反思后重新记录。
- `Retrieve` 在当前数据集的全图文本中取最相近的 1 个节点。`Feature`、`Neighbor`、`Degree` 分别查询文本、邻居列表和度数。格式错误或属性不存在时，工具返回错误信息并消耗当前步骤。
- `Finish[类别名]` 必须忽略大小写后与候选项完全一致。得到合法类别且评判通过时提前结束，否则在预算内反思并重试。最终采用最后一次尝试的预测，无有效预测计错。

## 复现

完成[环境配置和数据预处理](../README.md#环境与数据)后，在仓库根目录运行。

```bash
GPU=0 ./run.sh graph-counselor
```

[推理流程](counselor.py)调用[复合动作解析器](counselor_actions.py)、[角色提示词](prompts.json)和[模型接口](model.py)。每个数据集先用 1 个训练节点检查工具调用，测试成绩只统计测试节点。逐节点记录和总分分别位于 `runs/graph-counselor/records.sqlite` 和 `runs/graph-counselor/result.json`。

单独测速时运行 `GPU=0 ./run.sh counselor-pilot`。每个数据集按固定顺序取前 5 个训练节点，使用相同的推理流程。耗时和重复读取统计保存在 `runs/counselor-timing/`，与测试结果分开。
