# Graph-CoT

给定节点 ID 和候选类别，模型先决定要查什么，再根据图工具返回的内容继续推理。目标节点的文本需要通过工具读取。整个过程不更新模型权重。

## 与原作者实现的对比

对照 [GraphAgent](https://github.com/PeterGriffinJin/Graph-CoT/blob/faea29f7a42e32522d0262757729ac66169273fb/Graph-CoT/code/GraphAgent.py) 和 [运行脚本](https://github.com/PeterGriffinJin/Graph-CoT/blob/faea29f7a42e32522d0262757729ac66169273fb/Graph-CoT/scripts/run_GraphCoT.sh)。

| 环节 | 原作者示例 | 本实验 |
|---|---|---|
| 任务 | 在给定图上回答自然语言问题 | 在五个文本属性图上预测一个类别，使用 `Finish[类别名]` 结束 |
| 模型与调用 | 示例使用 GPT-3.5-Turbo-16k，每步分别请求 Thought 和 Action | 使用本地 Qwen3.5-4B 和 vLLM，每步在一次调用中生成推理和动作，由程序执行动作并追加观察结果 |
| 图接口 | 按具体图的属性和关系调用图工具 | 节点仅提供 `text`，边统一为无向 `connected`。保留文本检索、查属性、查邻居、查度数四类操作 |
| 示例 | 按图问答任务提供示例 | 每个数据集使用固定划分中的第一个训练节点，演示读文本、查邻居和提交类别 |

## 实验设置

- 每个节点最多 10 步，与上游示例相同。关闭原生思考，温度为 0，每步最多生成 160 个 token，遇到换行后的 `Observation` 停止生成。
- `RetrieveNode` 使用 E5 和 FAISS 在当前数据集的全部节点文本中取最相近的 1 个节点。示例展示最多 220 个字符和 3 个邻居 ID，实际查询邻居时返回对应的邻居列表。
- 每步解析首个符合 `Action 1: NodeFeature[42, text]` 形式的动作。格式错误会得到无效动作反馈，并消耗当前步。
- 先忽略大小写，将 `Finish` 的参数与候选类别进行精确匹配。未精确匹配时，在答案中查找完整类别名并取最长者。达到步数上限仍未提交答案，或无法匹配类别，均计错。

## 复现

完成[环境配置和数据预处理](../README.md#环境与数据)后，在仓库根目录运行。

```bash
GPU=0 ./run.sh graph-cot
```

[评测程序](evaluate.py) 将每个数据集的测试节点按每块 250 个分组。逐节点预测写入 `runs/graph_cot/pred_*.jsonl`。入口最后调用[评分程序](score.py)汇总全部分块，完整评测的总数应为 25,000。
