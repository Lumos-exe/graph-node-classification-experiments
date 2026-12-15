# 复现说明

## 运行口径

- Graph-CoT 关闭模型原生思考，最多交互 10 步，每步上限 160 个新 token。一次处理 250 个节点。用 `python3 graph_cot/score.py runs/graph_cot` 汇总五份完整预测，确认总数为 25,000。分块写出的 accuracy.json 仅反映当前块。保留实际运行时的动作解析逻辑，部分输出无法形成有效动作。
- Search-R1 开启原生思考。每批 32 题，每题 5 条轨迹，最多两轮，检索前三条。最终评分在 `runs/search_r1/eval_final/accuracy.json`。模型只对生成部分学习，检索观察作为下一轮输入。
- Search-o1 关闭原生思考，每组四题，最多 10 轮、5 次搜索，每次取前 10 条。按最后一个合法的 boxed 候选解析，合并会核验两组分片的重复和遗漏。结果在 `runs/search_o1/accuracy.json`。
- TRN 关闭原生思考。训练提示使用种子 1024，每题抽取最多三个邻居，生成一个训练样本。该参数组合对照服务器存档的 3,785 条训练提示全部匹配。训练本身用种子 43，每批 32 题，每题 8 条轨迹，共 119 批。评测前核对训练记录和最终权重，并冻结输入。结果在 `runs/trn-final/result.json`。
- Graph Counselor 用 E5 检索节点，保留单独规划、动作、判断和反思的流程。结果目录为 `runs/graph-counselor/`。
- HippoRAG2 和 RouteRAG 使用相同的未标注全图语料、实体和关系抽取模板，分别建索引和完成分类。OpenIE 批量上限为 96，在 `runs/shared-openie/` 记账，失败记录单独补抽。两种方法在同一文件系统内以硬链接共享抽取结果。HippoRAG2 取前五篇，RouteRAG 用四轮、前三条、每组五条轨迹的两阶段训练。结果分别在 `runs/hipporag2/` 和 `runs/routerag/`。单个数据集会先生成压缩预测，全部完成后才有 result.json。
- 除 Graph-CoT 外，上述方法的单次生成上限为 2,048 个新 token。原生思考开关不影响提示词中要求的显式推理步骤。

## 验证边界

代码整理时在服务器隔离目录用 CPU 做了模块导入、数据划分、TRN 训练提示、RouteRAG 输入构建和共享抽取初始化检查。Search-o1 的数据加载器已在五套图上逐一确认 5,000 个测试节点。没有重新运行全量 GPU 训练和评测。

仓库统一目录、解释器和启动方式，保留模型调用、训练损失、动作协议、标签解析和计分逻辑。训练期间使用的临时恢复状态没有打包。TRN 用本次生成的输入清单摘要绑定评测，恢复时会检查该摘要。正式记录中的 TRN 曾由不同 PyTorch、Transformers 版本共同完成，跨环境逐词输出不保证相同。比较接近的分数时应固定环境复测。

共享抽取从空数据库开始。原运行曾复用部分已完成的抽取，因此重新建库的结果可能不同。arXiv 约有 17 万篇文档，全图索引对内存和磁盘要求很高。原任务使用过分块恢复，相关代码需要对应的中间文件。空目录启动走直接建库流程，尚未在原机器上验证从零到全量完成。不要手工创建恢复标记。

## 源码来源

[来源清单](source-sha256.txt) 按整理后的相对路径列出服务器原文件的 SHA-256，供追溯。部分文件经过改名、相对路径替换、移除独立基线或部署代码，因此该清单不用于校验整理后的文件。当前提交可用 Git 校验。

- [Graph-CoT](https://github.com/PeterGriffinJin/Graph-CoT)、[Search-R1](https://github.com/PeterGriffinJin/Search-R1) 和 [TRN-R1-Zero](https://github.com/superallen13/TRN-R1-Zero) 使用服务器实验入口及其直接依赖。
- [Search-o1](https://github.com/RUC-NLPIR/Search-o1/tree/c76a700fb2a948039ada577c03b3be958aa57282) 使用完成评测后封存的推理、提示和合并代码。
- [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG/tree/d5c8329422e0a0b834a15874545cb6a74b4f9b26)、[RouteRAG](https://github.com/YucanGuo/RouteRAG/tree/244d30d83c2ed289c0fb2ee072ba938ec3f65e3f) 和 [Graph Counselor](https://github.com/gjq100/Graph-Counselor/tree/114b24ef2f5add4b32428c5c755d86bce7456497) 的来源记录在 [assets.json](../graph_methods/assets.json)。本地模型及向量提供器在 adapters.py 中接入。
- 随附的上游许可见 [licenses](../licenses/)。其他上游内容保留各自的权利归属。
