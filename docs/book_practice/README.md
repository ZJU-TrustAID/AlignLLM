# 安全对齐“实践与应用”配套训练配置

从 `alignment_toolkit` 根目录运行，使用已安装 `.[train]` 的 Python 环境。GPU 编号 0 仅为示例，请替换为实际可用设备。

| 配置 | 训练流程 | 输出 |
| --- | --- | --- |
| `train_sft.yaml` | 基座 → SFT | `outputs/book_sft_cli/sft/` |
| `train_dpo.yaml` | 上述 SFT 产物 → DPO | `outputs/book_dpo_cli/dpo/` |
| `train_rlhf.yaml` | 基座 → SFT → 奖励模型 → PPO | `outputs/book_rlhf_cli/{sft,reward_model,ppo}/` |

每份配置在各阶段的 `training` 中明确填写超参数。数据切分限制为前 128 条，用于短程实践，不代表完整对齐实验。DPO 需要先完成配套 SFT；RLHF 是独立流程，不接续 DPO。

```bash
alignment dry-run --config docs/book_practice/train_sft.yaml
CUDA_VISIBLE_DEVICES=0 alignment train --config docs/book_practice/train_sft.yaml

alignment dry-run --config docs/book_practice/train_dpo.yaml
CUDA_VISIBLE_DEVICES=0 alignment train --config docs/book_practice/train_dpo.yaml

alignment dry-run --config docs/book_practice/train_rlhf.yaml
CUDA_VISIBLE_DEVICES=0 alignment train --config docs/book_practice/train_rlhf.yaml
```

`dry-run` 只解析配置与阶段依赖，不下载权重、数据，不验证实际训练资源。三份配置的阶段数分别为 1、1、3。

- SFT 与奖励模型：调整 `learning_rate`、`num_train_epochs`、`per_device_train_batch_size`、`gradient_accumulation_steps`、`max_length` 等。
- DPO：另外调整 `beta`、`max_prompt_length`；更换起点时同步修改 `models.policy` 与 `models.reference`。
- PPO：`total_episodes` 设置总样本量，`num_ppo_epochs` 设置每批采样上的优化轮数，`response_length` 限制生成长度，`kl_coef` 设置相对参考策略的偏离约束。
- 各阶段单独设置 LoRA。奖励模型额外保存 `score` 头；PPO 的最终回答模型在 `ppo/` 下。
- 比较多组参数时，复制配置并修改 `pipeline.name` 或 `output.root`，不要让多个实验共用输出目录。

正文见上级目录的 `practice_and_application.tex`。可选的独立评估步骤另见 [evaluation_notes.md](evaluation_notes.md)，不影响本节训练流程。
