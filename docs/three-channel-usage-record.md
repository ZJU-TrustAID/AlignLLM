# AlignLLM 三种训练使用渠道记录

记录日期：2026-12-09。工具包目录：工具包根目录。

本文记录环境配置、命令行训练、Python 训练和独立前端的用法，供后续教程引用。支持 SFT、DPO、RLHF，RLHF 自动依次执行 SFT、奖励模型训练和 PPO。

## 1. 环境配置

首次配置或补装依赖：

```bash
cd /path/to/AlignLLM
bash setup.sh
conda activate alignment-toolkit
```

安装脚本会创建或复用环境，安装默认 TRL 训练依赖并执行自检。已有环境不用删除重建。脚本本身不启动训练，也不下载模型权重。终端应用提示为英文，网页支持中英文，模型和数据原文保持原样。

模型可以填写本地目录或 Hugging Face ID。CLI/Python 默认使用 Hugging Face 缓存；网页/Hub 保留共享 `models/` 目录的配置方式。`gpus` 控制物理可见设备，训练使用当前的模型自动分配方式。

## 2. 命令行：训练参数仅从 YAML 读取

```bash
alignment train --config examples/train_sft.yaml
alignment train --config examples/train_dpo.yaml
alignment train --config examples/train_rlhf.yaml
```

三个命令选择其一运行，先编辑对应 YAML 的模型、数据、GPU、训练参数和输出目录。训练 CLI 不接受学习率、model 等覆盖参数。

| 配置 | 主要内容 |
| --- | --- |
| [train_sft.yaml](../examples/train_sft.yaml) | 指令数据、SFT 参数、LoRA、输出位置 |
| [train_dpo.yaml](../examples/train_dpo.yaml) | 偏好数据、DPO beta 与训练参数、LoRA、输出位置 |
| [train_rlhf.yaml](../examples/train_rlhf.yaml) | 三组数据和 `training.sft` / `training.reward` / `training.ppo` |

YAML 的 `gpus: []` 继承启动进程的可见设备；非空列表由工具包设置可见卡。例如：

```yaml
gpus: [4, 5]
```

配置检查不加载模型：

```bash
alignment resolve --config examples/train_rlhf.yaml
alignment dry-run --config examples/train_rlhf.yaml
```

终端显示实际训练阶段、进度和模型保存位置。默认拒绝覆盖已有阶段目录；比较实验时修改输出目录。显式 `output.collision: overwrite` 才允许替换该阶段产物。

## 3. Python：直接修改代码，不传任务参数

```bash
python examples/train_sft.py
python examples/train_dpo.py
python examples/train_rlhf.py
```

三个独立脚本直接实例化 `Aligner`，使用 `with` 自动管理资源。模型、数据、GPU、参数与输出目录都写在脚本内，使用前直接修改：

- [SFT 示例](../examples/train_sft.py)
- [DPO 示例](../examples/train_dpo.py)
- [RLHF 示例](../examples/train_rlhf.py)

默认 GPU 为 4、5，模型为 `Qwen/Qwen2.5-7B-Instruct`，可改为本地模型。DPO 可以使用指令模型，也可以将 model 改为自己的 SFT 产物。旧 `examples/train_python.py` 保留为 SFT 兼容入口。

最小调用结构：

```python
from alignment_toolkit import Aligner, SFTConfig


def show_log(event):
    print(event["line"], flush=True)


with Aligner(
    method="sft",
    model="/path/to/model",
    dataset="ultrachat_sft",
    training=SFTConfig(learning_rate=2e-5, epochs=1, batch_size=1),
    gpus=[4, 5],
    output_dir="outputs/my_sft",
) as aligner:

    result = aligner.train(on_event=show_log)
    # result.model_path：最终模型
    # result.config_path：持久保存的 training_config.yaml
    # result.log_path：持久保存的完整运行日志
```

这里没有配置 LoRA，使用全量训练；三个独立示例脚本中显式配置了 LoRA。任务结束、异常和 Ctrl+C 时，`with` 会关闭自己管理的训练进程；另一个线程可调用 `cancel()` 停止训练。

### YAML 和 Python 参数混用

```python
from alignment_toolkit import Aligner, RLHFConfig, PPOConfig


def show_log(event):
    print(event["line"], flush=True)


with Aligner(
    config="examples/train_rlhf.yaml",
    training=RLHFConfig(
        ppo=PPOConfig(
            learning_rate=3e-6,
            lora={"r": 16, "lora_alpha": 32,
                  "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        )
    ),
    gpus=[4, 5],
) as aligner:
    result = aligner.train(on_event=show_log)
```

优先级：Python 显式参数 > YAML > 默认值。上例替换 PPO 阶段配置，SFT 和奖励模型沿用 YAML。传入阶段对象会整体替换该阶段参数；对象中未填写的字段采用对象默认值，不会保留原 YAML 同阶段的其他字段。例如未写 `lora` 的对象默认使用全量训练。

可在训练前检查 `aligner.config`，或使用 `aligner.save_config(path)` 保存解析配置。训练时会另外保存实际运行使用的配置与 Trainer 参数。

## 4. 训练产物与运行记录

每个阶段的模型目录都包含：

| 文件 | 含义 |
| --- | --- |
| 模型权重和 tokenizer 文件 | 实际训练产物；启用 LoRA 且配置合并时保存合并产物 |
| `training_config.yaml` | 最终生效的完整流水线配置，包含已覆盖的参数、解析后的数据和绝对输出路径 |
| `trainer_config.json` | 该阶段实际创建的 TRL Trainer 配置，包含框架补齐的默认参数 |
| `training_manifest.json` | 阶段状态、模型实际输入来源、数据来源、LoRA 设置和产物路径 |
| `train.log` | Python 高层接口在最终模型目录保存的完整流水线日志 |

CLI 和 Python 使用相同的运行器保存配置。`TrainingResult.config_path` 和 `log_path` 指向模型输出目录中的持久文件；成功后不再依赖临时训练目录。单个阶段的 `training_config.yaml` 包含完整流水线，`trainer_config.json` 与 manifest 则对应当前阶段。

以 Python RLHF 示例为例：

```text
outputs/python_rlhf/
├── sft/
│   ├── training_config.yaml
│   ├── trainer_config.json
│   └── training_manifest.json
├── reward_model/
│   ├── training_config.yaml
│   ├── trainer_config.json
│   └── training_manifest.json
└── ppo/
    ├── training_config.yaml
    ├── trainer_config.json
    ├── training_manifest.json
    └── train.log
```

模型衔接：SFT 从所选基座初始化；奖励模型从 SFT 产物初始化，额外训练评分头；PPO 策略和 value 模型从 SFT 初始化，加载训练好的奖励模型评分。未另指定参考模型且使用全量 PPO 时，冻结的参考来自 SFT 产物；LoRA 模式按配置使用禁用适配器的参考策略。

Manifest 只有在模型保存成功后才标为 succeeded。Python 异常和 KeyboardInterrupt 发生在已启动的阶段时会记录失败或中断；进程被强制终止时可能留下 running，不能将其当成已完成。

## 5. 独立前端与 Hub

```bash
python web_demo/server.py --host 0.0.0.0 --port 8768
```

服务器本机访问 `http://127.0.0.1:8768`，当前服务器也可通过 `http://10.214.151.19:8768` 访问。端口可以换为其他空闲值。启动页面不加载训练模型，点击开始训练才创建训练进程。

进入工作台后，配置模型和 GPU，选择 SFT/DPO/RLHF、数据和训练参数，确认输出目录后启动。RLHF 由 04 参数设置提供基础参数，05 中的奖励模型与 PPO 参数留空时继承基础设置，填写后覆盖当前阶段。LoRA 默认跟随 04；手动勾选或取消后只影响对应阶段。CLI/Python 的阶段配置按自身 YAML/对象解析，不依赖网页表单。

独立页提供 AlignLLM 标题、重置和语言切换；Hub 内嵌时复用 Hub 顶栏。刷新恢复表单并重连任务，不重复启动训练。运行中锁定配置与重置，停止训练与清空日志分别操作；退出服务会清理所属训练进程。

更多说明：[使用指南](usage.md)、[独立 Demo](../web_demo/README.md)。
