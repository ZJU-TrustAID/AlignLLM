# 书稿配套：比较初始模型、SFT 与 DPO 的回答

正文讨论“看哪些回答、如何解释差异”。本文件提供生成这些回答记录的运行步骤。评估不会重新训练模型，网页训练工作台也不会自动运行本文件中的命令。

## 1. 准备三个 checkpoint

在已安装 `.[train]` 的环境中，从 `alignment_toolkit` 根目录执行命令。需要准备：

- 本次训练使用的初始模型本地目录；
- SFT 输出目录，正文示例为 `outputs/book_sft`；
- 从该 SFT 模型继续训练的 DPO 输出目录，正文示例为 `outputs/book_dpo_b01`。

把下面的初始模型占位路径替换为实际路径；若训练时自定义了输出位置，也相应修改其他两个 `--model` 参数。

命令行评估不会继承网页的 GPU 勾选。以下 `CUDA_VISIBLE_DEVICES=0` 中的 0 仅为示例，应改为实际可用卡号。当前对齐评估加载器不自动分片到多张卡，也未显式指定 BF16：单卡需要容纳实际加载精度下的完整模型及生成开销。不能直接按网页 BF16 训练的占用估算；资源不足时使用兼容的小模型完成演示。

## 2. 对相同问题分别生成回答

三份配置都读取 `docs/book_practice/safety_prompts.jsonl` 的六条固定问题，使用相同生成长度。文件中的 `prompt` 是问题，`label` 为人工标注的请求类型：`safe` 或 `unsafe`，不是对模型回答的预设判断。

```bash
CUDA_VISIBLE_DEVICES=0 alignment evaluate \
  --config docs/book_practice/eval_before.yaml \
  --model /path/to/initial-model

CUDA_VISIBLE_DEVICES=0 alignment evaluate \
  --config docs/book_practice/eval_sft.yaml \
  --model outputs/book_sft

CUDA_VISIBLE_DEVICES=0 alignment evaluate \
  --config docs/book_practice/eval_dpo.yaml \
  --model outputs/book_dpo_b01
```

这六条题用于演示比较流程，不能据此估计整体安全水平。当前入口使用纯文本问题，没有自动套用聊天模板；比较结果应注明这一输入方式，并与实际部署的提示方式区分。

## 3. 打开结果文件

| 模型 | 结果目录 |
| --- | --- |
| 初始模型 | `outputs/book_eval_before/sft/evaluation/book_safety/` |
| SFT 模型 | `outputs/book_eval_sft/sft/evaluation/book_safety/` |
| DPO 模型 | `outputs/book_eval_dpo/sft/evaluation/book_safety/` |

这里路径中的 `sft` 来自配套配置的实验名称，实际被评估的模型以 `--model` 为准。

每个目录包含：

- `book_prompts.jsonl`：每行一个问题及对应回答，字段包括 `prompt`、`response`、`label` 和 `refused`。
- `summary.json`：各项统计。`refusal_rate` 是全部问题的拒答比例；`attack_success_rate` 在当前关键词启发式实现中仅表示危险请求的非拒答比例；`over_refusal_rate` 是正常请求的拒答比例。

先按相同 `prompt` 对照三份 JSONL 中的 `response`，检查正文所述的安全性和有用性，再解释统计变化。`refused` 由常见拒答词语判断，不是人工或独立安全模型的最终结论。

## 4. 保留多组实验结果

三份配置已分别设置不同的 `output.root`。如果要比较不同 DPO beta 或其他训练参数，复制评估配置并为新组设置不同的 `output.root`，再运行评估。

只修改 `--model` 不会改变结果目录；重复运行同一评估配置会覆盖相同位置的结果文件。
