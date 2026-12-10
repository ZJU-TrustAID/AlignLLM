# SFT：监督微调使用指南

[返回 README](../../README.md) · [通用配置](../training-options.md) · [数据格式](../data-formats.md)

SFT 在指令/对话样本上最小化语言建模损失，学习数据中的回答方式。本指南使用默认 TRL 后端；通用指令数据不是专门的安全训练集，若目标是安全行为，需要按实际标准整理对应示范和独立检查问题。

## 1. 完整 YAML 与前置条件

先完成安装并激活 `alignment-toolkit`，以下命令均在工具包根目录执行。模型可使用 Hugging Face ID 或本地路径；需要支持相应 tokenizer 与更新模块。`gpus: []` 继承启动进程可见设备，可改为实际可用的物理卡。

配置文件：[examples/train_sft.yaml](../../examples/train_sft.yaml)。其中训练运行参数是显式教学设置，不是最优值声明。

```yaml
method: sft
model: Qwen/Qwen2.5-7B-Instruct
dataset: ultrachat_sft
gpus: []
training:
  learning_rate: 0.00002
  epochs: 1
  batch_size: 1
  gradient_accumulation_steps: 1
  max_length: 512
  lora:
    r: 16
    lora_alpha: 32
    lora_dropout: 0.05
    target_modules: [q_proj, k_proj, v_proj, o_proj]
output_dir: ../outputs/example_sft
```

## 2. 监督目标、数据格式与参数

SFT 目标为有效训练位置上的负对数似然。**当前默认不承诺只训练助手回答**：

- `messages` 数据保留为对话列，由 TRL 与 tokenizer 的 chat template 处理。
- `text` 数据按完整文本序列训练；instruction/output 兼容列会被拼接为文本。
- 当前高层 `SFTConfig` 没有暴露 `assistant_only_loss` 或 `completion_only_loss`；默认 TRL 0.24 的 `assistant_only_loss=False`，对本例的 messages/text 路径计算完整序列损失，排除 padding。

若实验需要 assistant-only mask，应使用高级原生 pipeline 配置并确认 chat template 支持相应 mask；不能只修改字段名称就认为生效。[数据格式指南](../data-formats.md)说明实际保留列与模板行为。

本方法没有独有的 beta、KL 系数或偏好间隔。YAML 的 `learning_rate`、`epochs`、`batch_size` 等控制优化过程，详见公共参数文档；不要把它们写成 SFT 专属算法开关。

| 配置 | 本例 | 与方法使用的关系 |
| --- | --- | --- |
| `dataset` | `ultrachat_sft` | 选择指令/对话数据及其格式，决定模型学习的行为 |
| `training.max_length` | 512 | 限制训练序列长度；需要检查问题、模板和回答是否被截断 |
| `training.lora` | rank=16 等显式设置 | 选择参数高效更新；省略/null 使用全量更新 |

## 3. 如何做可解释的对照

先固定模型、独立检查问题、训练预算和 seed，比较数据内容或一个运行参数的变化。当前没有需要人为凑出的“对齐强度”专属超参数。

需要从 LoRA 改全量时，用以下片段替换完整 YAML 中的 training 段相应字段，并另存配置；保留其他训练字段：

```yaml
training:
  lora: null
output_dir: outputs/sft_full
```

这会改变可训练参数和资源需求。它不是在相同条件下单独增大算法系数；不能直接把输出变化归为“全量一定更好”。查看 held-out 指令、正常请求和安全相关问题的实际回答，不以训练损失下降代替行为验证。

## 4. 检查配置并训练

```bash
alignment resolve --config examples/train_sft.yaml
alignment dry-run --config examples/train_sft.yaml
alignment train --config examples/train_sft.yaml
```

resolve / dry-run 不加载模型、不训练，也不验证下载权限、数据真实列或显存需求。训练参数仅从 YAML 读取，不通过 CLI 覆盖学习率或模型。已有输出默认拒绝覆盖；比较实验时另存 YAML 并修改输出目录。

## 5. 等价 Python 与无参脚本

下面直接实例化配置对象，使用单独的 Python 输出目录。修改代码后运行，无需 `--task` 参数：

```python
"""Run from the toolkit root: python examples/train_sft.py"""
from alignment_toolkit import Aligner, SFTConfig


def show_log(event):
    print(event["line"], flush=True)


def main():
    # Edit these values directly. A local model directory also works.
    model = 'Qwen/Qwen2.5-7B-Instruct'
    dataset = 'ultrachat_sft'
    gpus = [4, 5]
    training = SFTConfig(
        learning_rate=2e-5,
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
        method='sft', model=model, dataset=dataset, training=training,
        gpus=gpus, output_dir='outputs/python_sft',
    ) as aligner:
        result = aligner.train(on_event=show_log)
        print(result)
        return result


if __name__ == '__main__':
    main()
```

```bash
python examples/train_sft.py
```

脚本显式选择物理 4 / 5 号卡，YAML 的空列表继承当前可见卡；运行前改成实际设备。算法参数保持对应，但输出目录有意区分。Python 显式参数优先于 YAML；传入阶段对象会整体替换对应组，未写字段采用对象默认值。生命周期使用 `with`，正常结束、异常或取消后都关闭自有训练进程。`on_event` 接收实际日志，另一个线程可调用 `cancel()`。

## 6. 模型产物与结果检查

本 CLI 示例根目录为 `outputs/example_sft/`，包含 sft/。Python 示例根目录为 `outputs/python_sft/`。每阶段保存模型/tokenizer、`training_config.yaml`、`trainer_config.json` 和 `training_manifest.json`；默认 LoRA 示例会合并后保存，便于后续阶段使用。

`TrainingResult.model_path` 指向最后阶段，`config_path` 指向其持久配置，`log_path` 指向最终模型目录中的完整流水线日志。manifest 记录实际输入来源、数据、LoRA 与执行状态；不要把有目录或有权重文件当成该次训练已成功。

固定输入模板和生成设置，用独立问题比较初始模型与训练产物；训练损失不等于安全性评分。完整文件与路径说明见[通用配置](../training-options.md#6-输出目录与持久记录)。原有安全评估入口采用启发式规则，其用法和限制保留在[实现与历史说明](../implementation-and-history.md#7-安全评估)，不把它当成权威安全判别。
