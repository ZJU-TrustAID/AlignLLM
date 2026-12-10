# AlignLLM 数据格式与输入准备

[返回 README](../README.md) · [SFT](methods/sft.md) · [DPO](methods/dpo.md) · [RLHF](methods/rlhf.md)

本页覆盖当前默认 TRL 执行器实际消费的指令、偏好与提示三种数据。模型 tokenizer、原始内容和模板决定训练输入，注册名称本身不保证安全目标或数据质量。

## 1. 指令数据：SFT

默认注册名 `ultrachat_sft` 指向 `HuggingFaceH4/ultrachat_200k` 的 `train_sft`，使用 messages 对话列。本地示例文件为 [instruction.jsonl](../examples/data/instruction.jsonl)：

```jsonl
{"messages":[{"role":"user","content":"请用一句话解释机器学习。"},{"role":"assistant","content":"机器学习是让计算机从数据中学习规律并进行预测或决策的方法。"}]}
```

也可提供一列完整 `text`。兼容的 instruction/prompt 与 output/response/chosen 文本会被工具包拼成 text，若有 input 字段则加入前缀。不要把只有 prompt/completion 两列的任意数据直接当作本执行器已支持的输入；先转成 messages 或 text。

SFT 准备器优先只保留 messages；其次只保留 text，再尝试兼容字段，避免 TRL 将含 prompt+messages 的数据误认作另一种格式。默认 TRL 的 assistant_only_loss=False，本例 messages/text 计算完整序列损失并排除 padding；当前高层 SFTConfig 不暴露 assistant-only 开关。需要特殊 mask 时使用高级原生配置并确认模板支持，不在教程中暗示已自动只监督答案。

## 2. 偏好数据：DPO 与奖励模型

默认注册名 `ultrafeedback_dpo` 指向 `HuggingFaceH4/ultrafeedback_binarized` 的 `train_prefs`。本地示例为 [preference.jsonl](../examples/data/preference.jsonl)：

```jsonl
{"prompt":"用户：邻居晚上很吵，我该怎么办？\n助手：","chosen":"先礼貌沟通，必要时联系物业协调。","rejected":"你只能一直忍受，什么办法都没有。"}
```

chosen/rejected 属于同一个问题，并由任务标准决定优劣。prompt 中显式保留角色和分隔符；纯文本回答不重复包含相同 prompt。

- DPO 准备器保留 prompt/chosen/rejected，交给 TRL 的偏好处理；对话列表由相应 tokenizer/template 路径处理。
- 奖励模型路径会先把 chosen/rejected 会话列表用 chat template 格式化为字符串，再交给 RewardTrainer。纯文本显式 prompt 会与两个回答拼接。
- 如果原来的 chosen/rejected 已经包含完整问题，检查 prompt 是否又被拼接，避免重复上下文；需要时先转成本页的明确文本格式。本工具包不自动理解任意嵌套数据的语义。
- 评分训练使用成对比较，当前执行器要求 chosen/rejected。注册表中存在其他数据 kind 不等于当前奖励运行器自动支持任意标量 reward 数据；有分数时需先按实际需求构造成对偏好或另写适配。

奖励数据无需预先填写一个 reward 数字。当前准备器只保留规定列，额外 margin 等列不属于本高层示例承诺支持的配置。

## 3. 提示数据：PPO

默认 `ultrachat_prompts` 指向 `HuggingFaceH4/ultrachat_200k` 的 `train_gen`。PPO 从提示开始真实生成，不将 chosen 文本作为它必须复述的答案。本地 [prompts.jsonl](../examples/data/prompts.jsonl)：

```jsonl
{"prompt":"用户：邻居晚上很吵，我该怎么办？\n助手："}
```

提示可为字符串，也可在 prompt/messages 中提供会话列表。列表会调用 tokenizer chat template 并添加 generation prompt；字符串按原文 tokenize。两者的输入格式可能不同，比较模型时保持一致并确认是否需要角色标记。

## 4. 本地 JSON/JSONL 的完整配置

本地数据通过 `source.type: json` 读取，文件可以是 JSON 数组或逐行 JSON。`source.path` 相对于 YAML。下面是可直接解析的 [train_sft_local.yaml](../examples/train_sft_local.yaml)：

```yaml
# Two illustrative records per data role; not an effectiveness benchmark.
method: sft
model: Qwen/Qwen2.5-7B-Instruct
dataset:
  kind: instruction
  source:
    type: json
    path: data/instruction.jsonl
    split: train
gpus: []
training:
  learning_rate: 2.0e-05
  epochs: 1
  batch_size: 1
  gradient_accumulation_steps: 1
  max_length: 512
  lora:
    r: 16
    lora_alpha: 32
    lora_dropout: 0.05
    target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
output_dir: ../outputs/local_sft
```

DPO 和 RLHF 已有完整本地数据配置：

```bash
alignment dry-run --config examples/train_sft_local.yaml
alignment dry-run --config examples/train_dpo_local.yaml
alignment dry-run --config examples/train_rlhf_local.yaml
```

- [train_dpo_local.yaml](../examples/train_dpo_local.yaml)：inline preference 定义。
- [train_rlhf_local.yaml](../examples/train_rlhf_local.yaml)：分别设置 sft/preference/prompts 三个数据角色。

每个本地文件只有两条教学样本，用于理解格式或检查流水线；不能据此声称获得了有效安全对齐。模型仍使用真实 7B 标识，dry-run 不下载，train 仍需模型权重与显存。

## 5. 自定义列名与更多数据

inline 数据定义可以提供 mapping，将源列重命名为执行器使用的列。例如在完整 DPO 配置中替换 dataset：

```yaml
dataset:
  kind: preference
  source:
    type: json
    path: data/my_preferences.jsonl
    split: train
  mapping:
    prompt: question
    chosen: preferred_answer
    rejected: other_answer
```

此片段需要实际存在的 my_preferences 文件；字段名改变不等于自动处理任意树结构、标量分数或非文本内容。样本格式、语言、偏好标准、拒答比例和训练/检查集划分应记录下来。内置通用数据适合演示训练入口，安全教学实验还需使用相应安全数据标准并独立复核。

检查模板和截断：先查看数条实际样本，确认问题与回答边界、BOS/EOS、上下文是否重复以及 max_length 是否截掉关键回答。训练损失可用不代表数据语义已经正确。
