# Alignment Toolkit 使用指南

## 1. 环境配置

```bash
bash setup.sh
conda activate alignllm
```

脚本默认准备 PyTorch、Transformers、TRL、PEFT 等训练依赖并自检。终端的应用提示与训练阶段统一使用英文，网页支持中英文切换，模型与数据原文不翻译。

非网页 CLI/Python 参考幻觉：本地路径直接使用，HF ID 通过 Hugging Face 默认缓存加载。显式 `cache_dir` 可改变 HF 缓存位置；显式 `local_dir` 才请求工具包下载到指定目录。网页/Hub 保留共享 `models/<org>/<name>` 和完整旧目录复用逻辑。

`gpus` 是物理可见卡列表；空列表继承进程 `CUDA_VISIBLE_DEVICES`。不要把设备列表当成分布式训练，现有训练加载使用 Accelerate 的 `device_map=auto`。所有示例 GPU 应替换为自己可用设备。

## 2. 命令行：训练仅通过 YAML 配置

```bash
alignment train --config examples/train_sft.yaml
alignment train --config examples/train_dpo.yaml
alignment train --config examples/train_rlhf.yaml
```

先在 YAML 填写模型、数据、GPU、各阶段超参数和输出目录。训练命令不接受 `--model` 或学习率等覆盖参数。既有 `pipeline.stages` 配置继续支持，新简写配置与 Python 使用同一解析器。

可选辅助命令：

```bash
alignment resolve --config examples/train_sft.yaml
alignment dry-run --config examples/train_rlhf.yaml
```

resolve 展示展开配置；dry-run 还提示阶段数。均不加载模型、不训练，也不保证远端模型/数据可访问。

```yaml
method: sft
model: Qwen/Qwen2.5-7B-Instruct
dataset: ultrachat_sft
gpus: []
training:
  learning_rate: 0.00002
  epochs: 1
  batch_size: 1
  max_length: 512
output_dir: outputs/my_sft
```

同一目录下保存各阶段产物，如 `outputs/my_sft/sft/`；RLHF 则有 `sft/`、`reward_model/`、`ppo/`。终端显示实际阶段进度，结束只显示 Training complete 和阶段 Model artifacts 路径，不再打印整份结果 JSON。

各阶段同时保存展开后的 `training_config.yaml`。

默认拒绝覆盖已有阶段输出；另选目录即可重复实验。只有显式 `output.collision: overwrite` 才删除旧阶段目录；不允许覆盖输入模型目录或其父目录。CLI 与 Python 均先检查输出冲突，再加载模型。

模型、JSON 数据、缓存和输出相对路径均按 YAML 所在目录解析；注册文件内部的路径按注册文件所在目录解析。Python 显式路径参数按创建实例时的工作目录解析。完整规则见[相对路径指南](relative-paths.md)。

## 3. Python 调用

### 从 YAML 加载并逐项覆盖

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

### 显式 method 与阶段配置

```python
from alignllm import Aligner
from alignllm.configs import SFTConfig


def show_log(event):
    print(event["line"], flush=True)


aligner = Aligner(
    method="sft",
    model="/path/to/model",
    dataset="ultrachat_sft",
    training=SFTConfig(
        learning_rate=2e-5, epochs=1, batch_size=1,
        lora={"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]},
    ),
    gpus=[4, 5],
    output_dir="outputs/python_sft",
)

result = aligner.train(on_event=show_log)
aligner.close()
```

`method` 支持 sft、dpo、rlhf。`training` 分别使用 SFTConfig、DPOConfig、RLHFConfig；method 不匹配配置对象会立即报错。dataset 可以是注册名称，也可以是包含 kind/source/mapping 的完整定义。本地数据例如：

```python
dataset = {
    "kind": "preference",
    "source": {"type": "json", "path": "./data/preference.jsonl", "split": "train"},
    "mapping": {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"},
}
```

DPO 使用偏好数据，通过 `DPOConfig(beta=0.1, learning_rate=1e-5, ...)` 设置参数；可用 `reference_model` 指定独立参考模型。不指定时沿用 TRL 的参考策略，不把其他任意模型自动当作参考。

### RLHF 三阶段独立参数

```python
from alignllm import Aligner
from alignllm.configs import SFTConfig, RewardModelConfig, PPOConfig, RLHFConfig

aligner = Aligner(
    method="rlhf",
    model="/path/to/base-model",
    dataset={
        "sft": "ultrachat_sft",
        "preference": "ultrafeedback_dpo",
        "prompts": "ultrachat_prompts",
    },
    training=RLHFConfig(
        sft=SFTConfig(learning_rate=2e-5, epochs=1),
        reward=RewardModelConfig(learning_rate=1e-5, epochs=1),
        ppo=PPOConfig(learning_rate=5e-6, total_episodes=16,
                      response_length=64, kl_coef=0.05),
    ),
    output_dir="outputs/python_rlhf",
)
```

SFT 产物用于奖励模型初始化及 PPO policy；奖励模型产物传给 PPO。未使用 LoRA 的 PPO 会加载 SFT policy 快照作为冻结参考。LoRA 阶段保存可供后续阶段使用的合并产物，未使用 LoRA 时不尝试 adapter 合并。

基础阶段参数包括学习率、轮数、batch、梯度累积、长度、seed、bf16/fp16、max_steps、LoRA。PPO 独立提供 episodes、rollout、PPO epochs、KL/value/clipping 等参数。完整原生 TRL 选项仍可使用既有 pipeline YAML；高层配置对象保持常用参数清晰。

### YAML 与显式参数优先级

```python
aligner = Aligner(
    config="examples/train_rlhf.yaml",
    method="rlhf",
    training=RLHFConfig(ppo=PPOConfig(learning_rate=3e-6)),
    gpus=[4, 5],
)
```

显式参数优先于 YAML，再补默认值。上例整体替换 PPO 的训练参数，SFT/奖励模型沿用 YAML。指定阶段对象内未填写的字段采用该对象的默认值；0、False 等显式值不会被忽略。`gpus=[]` 表示继承父进程可见设备，不沿用 YAML 的指定列表。

显式 method 与已有 pipeline 不匹配时失败；不会把 SFT 的数据或参数静默当作 DPO 使用。可通过 `aligner.config` 查看展开配置，`save_config(path)` 保存。

### 执行和取消

三个无参示例为 `python examples/train_sft.py`、`python examples/train_dpo.py`、`python examples/train_rlhf.py`，直接修改脚本内配置，结束时显式调用 `aligner.close()`。高层 train 创建自有子进程，实时回调实际日志。`cancel()` 可由另一线程或回调触发；显式调用 `close()`、异常、回调失败及 Ctrl+C 均清理自己的进程组。返回 TrainingResult 包含最终模型路径、各阶段模型路径、配置路径和日志路径。config_path 和 log_path 指向最终模型目录里的持久文件。各阶段另保存 trainer_config.json 和 training_manifest.json，分别记录实际 Trainer 参数与模型衔接来源，不另造训练评分报告。

底层 AlignmentExperiment、TRLRunner 和扩展 registry 接口保留。高层接口不自动执行安全评估；原独立 evaluate 命令继续使用其已有评估配置，结果含义见原指南。

## 4. 独立在线 Demo

```bash
python web_demo/server.py --port 8768
```

访问 `http://127.0.0.1:8768`。无须启动 Hub，打开页面不加载模型。旧 `python docs/server.py` 保留兼容。

独立页顶栏提供标题、重置和中英文切换，Hub 内嵌隐藏独立顶栏，使用 Hub 控件。主体保持既有训练工作台。RLHF 页面提供三个独立配置区：04 为 SFT；05 内分别配置奖励模型与 PPO。各阶段可分别覆盖参数和 LoRA 设置，未填写时继承 04 参数设置，填写后单独覆盖。奖励模型可设置学习率、轮数、批量、梯度累积、最大长度；PPO 可设置学习率、批量、梯度累积及强化学习参数。输出目录下明确列出 sft/、reward_model/、ppo/。奖励模型从 SFT 产物初始化；LoRA 模式训练适配器及评分头 score，全量模式训练主干及评分头。PPO 自动读取训练好的奖励模型。

普通刷新恢复方法、数据、模型、参数和 GPU 选择，并查询已有任务，不重新提交训练。重置恢复当前工具表单，不删除模型，运行中禁用重置。清空日志与停止训练分别操作。退出服务会清理它拥有的训练进程组。

详细验证与边界见 [验证记录](interface-verification.md)。


命令行、Python、独立前端和实际产物位置统一记录见 [三种训练使用渠道](three-channel-usage-record.md)。


逐方法完整 YAML 与核心参数见 [SFT](methods/sft.md)、[DPO](methods/dpo.md)、[RLHF](methods/rlhf.md)。公共字段与优先级见[通用配置](training-options.md)，本地 JSON、模板和实际监督位置见[数据格式](data-formats.md)。
