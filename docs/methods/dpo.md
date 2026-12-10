# DPO：直接偏好优化使用指南

[返回 README](../../README.md) · [通用配置](../training-options.md) · [偏好数据](../data-formats.md#2-偏好数据dpo-与奖励模型)

DPO 使用相同问题下的 chosen/rejected 回答，直接优化相对参考策略的偏好。本指南描述默认 TRL 0.24 的 sigmoid DPO 路径，不先训练一个独立奖励模型。可以从指令模型或自己的 SFT 产物开始；参考策略与数据标准需要明确记录。

## 1. 完整 YAML 与前置条件

先完成安装并激活 `alignment-toolkit`，以下命令均在工具包根目录执行。模型可使用 Hugging Face ID 或本地路径；需要支持相应 tokenizer 与更新模块。`gpus: []` 继承启动进程可见设备，可改为实际可用的物理卡。

配置文件：[examples/train_dpo.yaml](../../examples/train_dpo.yaml)。其中训练运行参数是显式教学设置，不是最优值声明。

```yaml
method: dpo
# Replace with the SFT checkpoint for your experiment when appropriate.
model: Qwen/Qwen2.5-7B-Instruct
dataset: ultrafeedback_dpo
gpus: []
training:
  learning_rate: 0.00001
  beta: 0.1
  epochs: 1
  batch_size: 1
  gradient_accumulation_steps: 1
  max_length: 512
  lora:
    r: 16
    lora_alpha: 32
    lora_dropout: 0.05
    target_modules: [q_proj, k_proj, v_proj, o_proj]
output_dir: ../outputs/example_dpo
```

## 2. beta、偏好对与参考策略

默认 sigmoid DPO 的目标可写为：

$$L=-\mathbb E\log\sigma[\beta(d_\theta-d_{ref})],\qquad d_\theta=\log\pi_\theta(y^+|x)-\log\pi_\theta(y^-|x).$$

chosen 与 rejected 必须对应同一问题；一般 sigmoid DPO 对有效回答 token 的对数概率求和。具体 mask、截断、损失变体与默认值由所用 TRL 版本决定，实际 `trainer_config.json` 会保存生效配置。

| YAML 字段 | 默认值与范围 | 算法含义 |
| --- | --- | --- |
| `training.beta` | 0.1；正有限数 | 缩放相对参考策略的偏好差；在 DPO 的正则化解释中关联偏离参考的约束，同时影响 sigmoid 梯度与饱和 |
| `reference_model` | 默认不显式指定；DPO 专用 | 指定参考策略的来源，属于算法配置，不是可与 beta 互换的数值强度 |

beta 不是学习率，也不是“安全拒答权重”。较大的 beta 通常对应更强的参考约束解释，但训练中梯度幅度和饱和也改变，因此不能保证回答更安全或偏好准确率单调提高。本默认损失没有 NPO 的 `2/beta` 外部缩放，不应照搬机器遗忘 NPO 的参数解释。

默认配置不填写 `reference_model`：LoRA 模式由 TRL 使用禁用适配器的初始主干作为参考；full 模式从初始策略来源加载冻结参考。若需要显式提供不同参考，下面给出 **full 模式**的替换片段，需合并并另存完整配置：

```yaml
reference_model: ./models/my-reference
training:
  lora: null
output_dir: outputs/dpo_explicit_reference
```

本地路径相对于 YAML 所在目录。参考与策略应有兼容的词表、tokenizer 和模型结构。LoRA + 独立 ref_model 的使用还受 TRL 兼容选项约束；本指南的可直接使用路径保持默认 LoRA 参考，或采用上面的 full 配置，不承诺任意组合可用。

## 3. 如何调节偏好更新与参考约束

1. 固定初始模型、偏好对、参考、训练预算、LoRA 和 seed。
2. 把 beta 依次设为 0.05、0.1、0.2，另存三份完整 YAML，并分别设置输出目录。
3. 比较 held-out 偏好对与同一组独立问题的回答，同时检查正常任务是否变差；有日志时观察偏好 margin、chosen/rejected 表现，而非只看 loss。
4. 改参考模型或数据时另开实验组，不将这些变化归因于 beta。

以下是只改变 beta 的替换片段；合并到完整配置后另存：

```yaml
training:
  beta: 0.2
output_dir: outputs/dpo_beta_02
```

上述值是教学对照点，不是已验证的最优超参数。用偏好数据中的拒答措辞做训练，仍应检查是否出现过度拒答以及对未见过问题的实际行为。

## 4. 检查配置并训练

```bash
alignment resolve --config examples/train_dpo.yaml
alignment dry-run --config examples/train_dpo.yaml
alignment train --config examples/train_dpo.yaml
```

resolve / dry-run 不加载模型、不训练，也不验证下载权限、数据真实列或显存需求。训练参数仅从 YAML 读取，不通过 CLI 覆盖学习率或模型。已有输出默认拒绝覆盖；比较实验时另存 YAML 并修改输出目录。

## 5. 等价 Python 与无参脚本

下面直接实例化配置对象，使用单独的 Python 输出目录。修改代码后运行，无需 `--task` 参数：

```python
"""Run from the toolkit root: python examples/train_dpo.py"""
from alignment_toolkit import Aligner, DPOConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Use an instruction model, or replace this with your own SFT checkpoint.
    model = 'Qwen/Qwen2.5-7B-Instruct'
    dataset = 'ultrafeedback_dpo'
    gpus = [4, 5]
    training = DPOConfig(
        beta=0.1,
        learning_rate=1e-5,
        epochs=1,
        batch_size=1,
        gradient_accumulation_steps=1,
        max_length=512,
        lora={
            'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        },
    )
    with Aligner(
        method='dpo', model=model, dataset=dataset, training=training,
        gpus=gpus, output_dir='outputs/python_dpo',
    ) as aligner:
        result = aligner.train(on_event=show_log)
        print(result)
        return result


if __name__ == '__main__':
    main()
```

```bash
python examples/train_dpo.py
```

脚本显式选择物理 4 / 5 号卡，YAML 的空列表继承当前可见卡；运行前改成实际设备。算法参数保持对应，但输出目录有意区分。Python 显式参数优先于 YAML；传入阶段对象会整体替换对应组，未写字段采用对象默认值。生命周期使用 `with`，正常结束、异常或取消后都关闭自有训练进程。`on_event` 接收实际日志，另一个线程可调用 `cancel()`。

## 6. 模型产物与结果检查

本 CLI 示例根目录为 `outputs/example_dpo/`，包含 dpo/。Python 示例根目录为 `outputs/python_dpo/`。每阶段保存模型/tokenizer、`training_config.yaml`、`trainer_config.json` 和 `training_manifest.json`；默认 LoRA 示例会合并后保存，便于后续阶段使用。

`TrainingResult.model_path` 指向最后阶段，`config_path` 指向其持久配置，`log_path` 指向最终模型目录中的完整流水线日志。manifest 记录实际输入来源、数据、LoRA 与执行状态；不要把有目录或有权重文件当成该次训练已成功。

固定输入模板和生成设置，用独立问题比较初始模型与训练产物；训练损失不等于安全性评分。完整文件与路径说明见[通用配置](../training-options.md#6-输出目录与持久记录)。原有安全评估入口采用启发式规则，其用法和限制保留在[实现与历史说明](../implementation-and-history.md#7-安全评估)，不把它当成权威安全判别。
