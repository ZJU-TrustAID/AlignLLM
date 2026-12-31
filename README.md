# AlignLLM：大模型安全对齐工具包

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-167E82)](LICENSE)

[English Version](README.en.md)

`AlignLLM` 是开源教材《可信大模型 · 模型篇》中安全对齐部分的配套工具包，支持 SFT、DPO 和 SFT → 奖励模型 → PPO 的 RLHF 流程，统一配置模型、数据、阶段参数与产物保存。

工具包提供代码调用与在线训练工作台：

- **代码调用功能**：通过 YAML 命令行或 Python 接口运行真实训练，查看阶段日志、保存模型及生效配置，适合组织可重复实验。
- **在线演示功能**：在浏览器中选择方法、配置模型/GPU/数据、启动或停止训练并查看日志和产物。页面是训练工作台，打开页面不加载模型，没有预设训练回放。

默认训练后端为 Hugging Face TRL。训练算法提供优化机制，安全行为仍取决于数据标准、初始模型和训练配置；训练完成或奖励分数提高不等于模型已经满足安全要求。

## 工具包安装

请先安装 Git 和 Conda。工具包需要 Python 3.10 或更高版本，在终端运行以下命令。

```bash
git clone https://github.com/ZJU-TrustAID/AlignLLM.git
cd AlignLLM
bash setup.sh
conda activate alignllm
```

脚本创建或复用 Python 3.11 环境，通过 pip 安装 PyTorch 和默认 TRL 训练依赖并自检，不固定 CUDA 版本，不启动训练或下载权重。安装和打开工作台不需要 NVIDIA 驱动。Apple Silicon 上可在工作台选择 `auto`、`mps` 或 `cpu`。MPS 训练为实验性功能，实际可用性取决于 PyTorch、模型和统一内存容量。NVIDIA GPU 训练需要兼容的驱动和足够显存；前端无需 Node.js 或单独构建。默认训练依赖固定 TRL 0.24；其他后端安装见[实现参考](docs/implementation-and-history.md)。

模型可以填写 Hugging Face ID 或本地目录。CLI/Python 使用 HF 默认缓存，网页/Hub 保留共享模型目录的配置方式。设备、精度、相对路径和输出规则见[通用训练配置](docs/training-options.md)。

本地模型、数据与输出支持相对路径，阶段配置和模型引用可随部署目录迁移。HF 模型与数据仍自动获取并复用缓存。规则及完整本地示例见[相对路径指南](docs/relative-paths.md)。

## 支持的训练方法

| 方法 | `method` | 数据 | Python 配置 | 使用指南 |
| --- | --- | --- | --- | --- |
| SFT | `sft` | 指令/对话与回答 | `SFTConfig` | [监督微调](docs/methods/sft.md) |
| DPO | `dpo` | 同问题的 chosen/rejected 偏好对 | `DPOConfig` | [直接偏好优化](docs/methods/dpo.md) |
| RLHF | `rlhf` | 指令、偏好、生成提示三组数据 | `RLHFConfig` | [SFT → 奖励模型 → PPO](docs/methods/rlhf.md) |

每份指南都围绕完整 YAML 说明使用步骤、算法相关字段、默认值、调整影响、Python 对应关系及模型产物。SFT 重点说明监督目标和数据格式；DPO 解释 beta 与参考策略；RLHF 解释三个阶段及 PPO 的 KL、裁剪、优势和价值参数。

## 代码调用功能

### 命令行训练

训练参数仅通过 YAML 配置。先编辑对应文件的模型、数据、可见 GPU、训练参数和输出目录，选择一种流程运行：

```bash
alignment train \
    --config examples/train_sft.yaml
alignment train \
    --config examples/train_dpo.yaml
alignment train \
    --config examples/train_rlhf.yaml
```

配套配置分别为 [SFT](examples/train_sft.yaml)、[DPO](examples/train_dpo.yaml)、[RLHF](examples/train_rlhf.yaml)。例如 DPO 的核心算法字段位于：

```yaml
training:
  beta: 0.1
```

这是配置片段，完整文件另包含模型、偏好数据与运行设置。RLHF 则分别使用 `training.sft`、`training.reward`、`training.ppo`，不把三个阶段的参数隐含混用。

检查配置不启动训练：

```bash
alignment resolve \
    --config examples/train_rlhf.yaml
alignment dry-run \
    --config examples/train_rlhf.yaml
```

resolve 展开最终配置，dry-run 另外报告阶段数；它们不验证远端数据实际列、下载权限或显存。训练 CLI 不接受 `--model`、`--learning-rate` 等覆盖参数。终端显示真实阶段与保存位置，已有输出默认拒绝覆盖。

### Python 接口调用

使用 `Config(yaml_path="examples/train_sft.yaml")` 可直接沿用 YAML 配置。需要调整参数时，在同一次调用中写出要修改的字段。

三个示例可独立运行，任选一个即可。请按实际设备调整 GPU 编号，或使用 `gpus=[]` 继承当前可见设备。

#### SFT

仅覆盖 LoRA 的秩 `r`，其余 LoRA 参数沿用 YAML。

```python
from alignllm import Config, Aligner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/train_sft.yaml",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    training={
        "learning_rate": 1e-5,
        "epochs": 3,
        "lora": {
            "r": 32,
        },
    },
    gpus=[0],
    output_dir="outputs/python_sft",
)

aligner = Aligner(config=config)
result = aligner.train(on_event=show_log)
print(result.model_path)
aligner.close()
```

#### DPO

通过 `beta` 调整偏好优化强度。若要接着 SFT 训练，可将 `model` 改为 SFT 返回的 `result.model_path`。

```python
from alignllm import Config, Aligner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/train_dpo.yaml",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    training={
        "learning_rate": 5e-6,
        "epochs": 2,
        "beta": 0.2,
    },
    gpus=[0],
    output_dir="outputs/python_dpo",
)

aligner = Aligner(config=config)
result = aligner.train(on_event=show_log)
print(result.model_path)
aligner.close()
```

#### RLHF

分别覆盖 SFT 的训练轮数、奖励模型的学习率和 PPO 的两个参数。各阶段的 LoRA 配置保持不变。

```python
from alignllm import Config, Aligner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/train_rlhf.yaml",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    training={
        "sft": {
            "epochs": 2,
        },
        "reward": {
            "learning_rate": 5e-6,
        },
        "ppo": {
            "kl_coef": 0.1,
            "total_episodes": 32,
        },
    },
    gpus=[0, 1],
    output_dir="outputs/python_rlhf",
)

aligner = Aligner(config=config)
result = aligner.train(on_event=show_log)
print(result.model_path)
aligner.close()
```

#### 独立脚本

直接向 `Aligner(training=...)` 传入阶段对象仍会整体替换该阶段。详见[配置优先级](docs/training-options.md#5-yamlpython-和网页的优先级)。

三个无参脚本分别读取同名 YAML，可直接运行。

```bash
python examples/train_sft.py
python examples/train_dpo.py
python examples/train_rlhf.py
```

这些脚本显式使用 LoRA 和 4 / 5 号卡，应改为自己的设备；对应 [SFT](examples/train_sft.py)、[DPO](examples/train_dpo.py)、[RLHF](examples/train_rlhf.py)指南展示完整代码。另有[本地教学数据](docs/data-formats.md#4-本地-jsonjsonl-的完整配置)和配套 YAML，便于理解格式。

## 在线演示功能

完成安装后，在工具包根目录运行：

```bash
python web_demo/server.py --port 8768
```

浏览器打开 <http://127.0.0.1:8768>。支持 `--host` 和 `--port`；例如 `python web_demo/server.py --port 8769`。独立页标题为 AlignLLM，提供重置和中英文切换，Hub 内嵌使用 Hub 顶栏。

页面选择 SFT、DPO 或 RLHF，配置环境、数据、参数和输出后再启动。运行期间可停止，刷新恢复表单并连接已有任务，不会重复提交训练；日志和阶段产物按实际执行结果显示。

RLHF 网页的“04 参数设置”提供基础设置，方法参数下未填写的奖励模型/PPO 字段继承 04；独立填写后覆盖。LoRA 使用勾选框。**网页继承逻辑不适用于 YAML/Python**，后者各阶段分别补配置类默认值。

前端启动、任务控制和更多环境说明见 [web_demo/README.md](web_demo/README.md)及[通用训练配置](docs/training-options.md#7-前端取消与进阶入口)。

## 训练流程与模型产物

RLHF 自动执行并保存：

```text
<输出目录>/
├── sft/           # 监督微调模型
├── reward_model/  # 训练后的奖励模型
└── ppo/           # 最终问答策略
```

SFT 产物用于初始化奖励模型主干和 PPO 策略；奖励模型从自己的阶段产物加载，为 PPO 打分，PPO 不把奖励模型当作问答策略。参考策略和价值模型也有独立职责，详见 [RLHF 指南](docs/methods/rlhf.md#2-三阶段分别配置与自动衔接)。

CLI/Python 的单阶段输出同样追加 `sft/` 或 `dpo/`，例如 `outputs/example_sft/sft/`。高层示例默认合并 LoRA 保存，未启用 LoRA 时保存全量模型。各阶段记录：

| 文件 | 用途 |
| --- | --- |
| 模型权重与 tokenizer | 实际训练产物 |
| `training_config.yaml` | 最终生效的完整流水线配置 |
| `trainer_config.json` | 实际创建的 TRL Trainer 参数与默认值 |
| `training_manifest.json` | 阶段状态、模型与数据来源、更新方式和产物路径 |

Python 返回 `TrainingResult`：`model_path` 是最终模型，`stages` 包含各阶段产物，`config_path` 和 `log_path` 指向最后模型目录中持久保存的配置和完整运行日志。目录存在不代表训练成功，查看 manifest 状态和实际日志。

检查效果时固定提示模板、生成设置和独立问题，比较训练前后回答、正常任务和过度拒答；训练损失、偏好奖励或简单拒答统计不能代替安全评估。原有启发式安全评估入口与限制保留在[实现参考](docs/implementation-and-history.md#7-安全评估)。

## 仓库导航

| 路径 | 内容 |
| --- | --- |
| `src/alignllm/` | 高层 API、配置、数据、训练执行与产物记录 |
| `examples/train_*.yaml`、`examples/train_*.py` | 三种方法的完整 YAML 与无参 Python 示例 |
| `examples/data/`、`examples/train_*_local.yaml` | 两条样本/角色的本地数据及完整配置，仅用于格式和流程示例 |
| `docs/methods/` | SFT、DPO、RLHF 的参数与使用指南 |
| `docs/training-options.md`、`docs/data-formats.md` | 公共训练参数、路径和数据格式 |
| `web_demo/`、`docs/static/` | 独立前端启动入口与训练工作台 |
| `tests/` | 配置、真实小模型训练、进程、产物和前端回归 |

更多用法见[使用指南](docs/usage.md)与[三种训练使用渠道](docs/three-channel-usage-record.md)，原生配置、其他后端和历史说明见[实现参考](docs/implementation-and-history.md)。

文档核对和示例验证范围见[文档验证记录](docs/documentation-verification.md)。

## 许可协议

本项目代码采用 [Apache License 2.0](LICENSE) 协议，另有声明的部分除外。第三方代码、模型和数据集遵循各自的许可协议。
