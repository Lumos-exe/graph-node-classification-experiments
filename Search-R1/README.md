# Search-R1

模型可以直接提交类别，也可以先检索节点文本，再根据检索结果分类。训练时对同一道题采样多条轨迹，用组内相对奖励更新策略。检索结果作为后续输入参与推理，损失只覆盖模型自己生成的 token。

## 与原作者实现的对比

对照[上游 GRPO 示例脚本](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/train_grpo.sh)、[交互代码](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py)和[问答奖励函数](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/verl/utils/reward_score/qa_em.py)。

| 环节 | 原作者示例 | 本实验 |
|---|---|---|
| 任务与模型 | Natural Questions 问答，Qwen2.5-3B | 五个图的训练节点混合训练一个 Qwen3.5-4B LoRA 适配器 |
| 检索 | 通过检索服务查询问答语料 | 用 E5 和 FAISS 检索目标节点所属图的全部节点文本，每次取 3 条，每条最多 600 个字符。没有直接查询图边的操作 |
| 训练 | 使用 verl，每批 512 题，更新小批量 256 题 | PyTorch 和 PEFT 更新语言模型层，另一张 GPU 用 vLLM 采样。每批 32 题，更新小批量 8 题 |
| 策略更新 | 在微批次内按有效 token 平均损失，使用学习率预热和熵正则项 | 先在每条轨迹内平均生成 token 的损失，再对轨迹等权平均，使用固定学习率，不加熵正则项 |
| 生成预算 | 每轮最多 500 个 token，最多 2 轮交互，未作答时再生成 1 次 | 每条轨迹最多生成 2 次（含最终回答），每次上限为 2,048 个 token，训练时每题采样 5 条轨迹 |
| 答案评价 | 使用规范化后的问答精确匹配 | 将目标答案换为单个类别名称，沿用同一规范化规则，并要求模型确实返回答案动作 |

## 实验设置

- **输入**　节点文本最多 1,500 个字符，附候选类别和动作说明。开启 Qwen 原生思考，初始提示最多 2,048 个 token，超长时保留首尾各半。上下文上限为 16,384 个 token。
- **交互**　解析首个完整的 `<search>` 或 `<answer>`。首轮搜索会将返回文本写入 `<information>`，首轮动作无效时则返回格式提示。模型最多能使用一次检索结果，25,000 个测试节点中有 407 个在第二次生成后仍未提交答案，均按错误计分。
- **训练参数**　种子 43，训练 1 遍，共 3,785 题、119 个采样批次。采样温度 1.0，LoRA 秩 16、alpha 32、dropout 0。AdamW 学习率 `1e-6`，KL 系数 0.001，裁剪范围 0.8 至 1.2。每 20 个采样批次保存一次，正式评测使用最终适配器。
- **计分**　训练答对奖励 1，否则为 0。评测每题生成 1 条轨迹，温度为 0，每批 16 题。评分将提示和生成文本拼接，跳过提示中的答案示例，取最后一个答案标签。匹配前统一小写，去除英文冠词和标点，并合并空白。没有答案动作计错。

## 复现

完成[环境配置和数据预处理](../README.md#环境与数据)后，在仓库根目录依次运行。

```bash
GPU=0 ROLLOUT_GPU=1 PORT=18438 ./run.sh search-r1-train
GPU=0 PORT=18439 ./run.sh search-r1-eval
```

[训练](train.py)与[评测](evaluate.py)使用相同的[动作协议](protocol.py)和[评分函数](reward.py)。最终适配器位于 `runs/search_r1/ckpt/final/`，准确率保存在 `runs/search_r1/eval_final/accuracy.json`。
