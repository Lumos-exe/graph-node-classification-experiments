# TRN-R1-Zero

模型根据目标节点和一跳邻居的文本，从编号类别表中选择一个类别。训练时根据邻居信息对分类的帮助程度调整奖励。评测时直接读取预先构造的上下文，无需在线调用图工具。

## 与原作者实现的对比

对照[上游数据与任务说明](https://github.com/superallen13/TRN-R1-Zero/blob/7188e20302489a0f1adafa6d19bde3ce2e28e822/README.md)、[训练提示构建脚本](https://github.com/superallen13/TRN-R1-Zero/blob/7188e20302489a0f1adafa6d19bde3ce2e28e822/scripts/train/build_train_prompts.sh)和[训练脚本](https://github.com/superallen13/TRN-R1-Zero/blob/7188e20302489a0f1adafa6d19bde3ce2e28e822/scripts/train/train.sh)。

| 环节 | 原作者示例 | 本实验 |
|---|---|---|
| 划分 | 在 CiteSeer 和 History 上训练，并评估跨数据集泛化 | 每个目标图抽取 1% 训练节点，混合训练一个适配器，再分别评测同一批图中的留出节点 |
| 提示构建 | 脚本每个训练节点构造 10 份样本，启用 `--fix_k`，最多 3 个邻居 | 每个节点构造 1 份样本。非孤立节点随机选择 1 到 3 个邻居，数量不超过节点度数 |
| 模型与训练 | Qwen2.5-7B-Instruct 和 verl，每批 512 题，更新小批量 128 题 | Qwen3.5-4B 和 LoRA，每批 32 题，更新小批量 8 题。保留每题 8 条轨迹、1 遍训练和邻居增益奖励 |
| 长度 | 训练脚本输入上限 4,096，输出上限 1,024 | 保留输入上限，输出上限改为 2,048 个 token，关闭原生思考 |
| 评测 | 上游提供分数据集评测及多种指标 | 预先固定邻居和输入 token，使用最终适配器贪心解码，按类别编号计算准确率 |

## 实验设置

- **邻居与提示**　使用 `simple` 系统提示和种子 1024。训练时无放回采样，孤立节点不加邻居。评测时度数不超过 3 的节点使用全部邻居，度数更高的节点固定抽取 3 个。输入超长时保留首尾各 2,048 个 token。
- **难度与奖励**　使用 all-MiniLM-L6-v2 编码节点文本与类别名称，比较一层图传播前后正确类别相对最强错误类别的相似度差。正向增益记为 `h`，负增益截为 0。格式无效得 0，否则奖励为 `10 × h × (0.1 + 是否答对)`，答对项取 1 或 0。随后按同题 8 条轨迹进行组内标准化。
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

[训练程序](train.py)调用[格式与正确性奖励](trn_r1_zero/reward/nc.py)和[增益加权函数](trn_r1_zero/reward/nc_margin.py)。[评测准备](prepare_eval.py)核对训练批次及最终权重，写入 `runs/trn/eval_final_inputs/`。[评测程序](evaluate.py)按[类别解析规则](validation.py)计分，汇总结果位于 `runs/trn-final/result.json`。
