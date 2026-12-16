# TRN-R1-Zero

模型根据目标节点和一跳邻居的文本，从编号类别表中选择一个类别。训练时根据邻居信息对分类的帮助程度调整奖励。评测时直接读取预先构造的上下文，无需在线调用图工具。

## 与原作者实现的对比

对照[上游数据与任务说明](https://github.com/superallen13/TRN-R1-Zero/blob/7188e20302489a0f1adafa6d19bde3ce2e28e822/README.md)、[训练提示构建脚本](https://github.com/superallen13/TRN-R1-Zero/blob/7188e20302489a0f1adafa6d19bde3ce2e28e822/scripts/train/build_train_prompts.sh)和[训练脚本](https://github.com/superallen13/TRN-R1-Zero/blob/7188e20302489a0f1adafa6d19bde3ce2e28e822/scripts/train/train.sh)。

| 环节 | 原作者示例 | 本实验 |
|---|---|---|
| 划分 | 在 CiteSeer 和 History 上训练，并评估跨数据集泛化 | 每个目标图抽取 1% 训练节点，混合训练一个适配器，再分别评测同一批图中的留出节点 |
| 提示构建 | 每个训练节点构造 10 份样本，启用 `--fix_k` | 同样启用 `--fix_k`，每个训练节点构造 1 份样本，与其他训练方法保持相同的节点预算 |
| 模型与训练 | Qwen2.5-7B-Instruct 和 verl，每批 512 题，更新小批量 128 题 | Qwen3.5-4B 和 LoRA，每批 32 题，更新小批量 8 题。保留每题 8 条轨迹、1 遍训练和邻居增益奖励 |
| 长度 | 训练脚本输入上限 4,096，输出上限 1,024 | 保留输入上限，输出上限改为 2,048 个 token，关闭原生思考 |
| 评测 | 上游提供分数据集评测及多种指标 | 预先固定邻居和输入 token，使用最终适配器贪心解码，按类别编号计算准确率 |

## 实验设置

- **图与邻居**　五张图均按无向图处理。每对邻居在 `edge_index` 中各存正反两条边，去重并去除自环，传播时由 SGC 添加自环。训练和评测均无放回抽取 3 个一跳邻居，不足 3 个时使用全部邻居。
- **提示**　采用 `simple` 系统提示和邻居采样种子 1024。商品图的关系为共同购买，论文图的关系为引用。输入超长时保留首尾各 2,048 个 token。
- **难度与奖励**　使用 all-MiniLM-L6-v2 编码节点文本与类别名称，比较一层图传播前后正确类别相对最强错误类别的相似度差。正向增益记为 `h`，负增益截为 0。格式无效得 0，否则奖励为 `10 × h × (0.1 + 是否答对)`，答对项取 1 或 0。随后按同题 8 条轨迹进行组内标准化。
- **评分输入**　奖励函数仅接收模型生成的回复，聊天模板在关闭原生思考时填入的空思考块属于提示。模型自行生成的推理与答案标签按作者的格式规则处理。
- **标签范围**　[训练数据构建函数](trn_r1_zero/prompts/build_training_dataset.py)在全图上聚合文本表示，按每个节点的类别分别计算增益。只有训练节点的增益参与奖励计算。
- **训练参数**　训练种子 43，vLLM 采样器种子 0，温度 1.0。3,785 道题共 119 个采样批次。LoRA 秩 16、alpha 32、dropout 0，AdamW 学习率 `1e-6`，KL 系数 0.001，裁剪范围 0.8 至 1.2。
- **评测**　单卡双进程共享权重，每个进程固定每组 4 个节点。优先解析首个 `<answer>` 中的内容，缺少标签时检查整段输出。只接受合法的数字类别编号，无法匹配计错。

## 复现

完成[环境配置和数据预处理](../README.md#环境与数据)后，在仓库根目录依次运行。

```bash
GPU=0 ./run.sh trn-data
GPU=0 ROLLOUT_GPU=1 PORT=18438 ./run.sh trn-train
GPU=0 ./run.sh trn-eval
```

`trn-data` 调用[图构建脚本](../data/method_inputs.py)生成双向边，供邻居采样和 SGC 传播共同使用。[数据校验脚本](../data/check.py)从原始边表独立重建双向边集，核对五张图的边及 3,785 个训练节点的提示。可在训练前单独运行 `python3 data/check.py --files --prompts` 复核。

[训练程序](train.py)调用[格式与正确性奖励](trn_r1_zero/reward/nc.py)和[增益加权函数](trn_r1_zero/reward/nc_margin.py)。[评测准备](prepare_eval.py)核对训练批次及最终权重，写入 `runs/trn/eval_final_inputs/`。[评测程序](evaluate.py)按[类别解析规则](validation.py)计分，汇总结果位于 `runs/trn-final/result.json`。
