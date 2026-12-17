# AlignLLM 通用训练配置

[返回 README](../README.md) · [SFT](methods/sft.md) · [DPO](methods/dpo.md) · [RLHF](methods/rlhf.md) · [数据格式](data-formats.md)

本页解释运行参数、更新方式、路径和产物。DPO beta、PPO KL/裁剪/优势估计参数在各方法指南中结合完整 YAML 说明。

## 1. 安装和配置检查

获取代码后，在包含 `setup.sh`、`pyproject.toml` 与 `web_demo/` 的工具包根目录执行：

```bash
bash setup.sh
conda activate alignllm
```

默认安装或补装 PyTorch、Transformers、Datasets、Accelerate、TRL、PEFT 等依赖并自检。当前默认训练依赖固定 `trl==0.24.0`。安装本身不下载训练模型或数据，不启动训练；已有环境可重跑脚本补装。

```bash
alignment resolve --config examples/train_rlhf.yaml
alignment dry-run --config examples/train_rlhf.yaml
alignment train --config examples/train_rlhf.yaml
```

resolve 展开配置，dry-run 另外报告阶段数；均不加载模型，也不证明远端数据可访问、字段正确或显存足够。训练 CLI 只允许通过 YAML 配置，不用 `--learning-rate` 或 `--model` 覆盖训练参数。独立 evaluate 命令有自己的参数范围，不与训练混用。

## 2. 公共字段和默认值

| YAML 字段 | 高层默认值 / 示例 | 含义 |
| --- | --- | --- |
| `method` | 必选 sft / dpo / rlhf | 选择高层训练流程，不根据数据集名称猜测 |
| `model` | 必填 HF ID 或本地路径/模型映射 | 初始模型；RLHF 的 SFT 从这里开始 |
| `dataset` | 按方法补内置数据 | 注册名称或完整定义；RLHF 分 sft/preference/prompts |
| `gpus` | 空列表继承父进程可见设备 | 非空列表为实际物理卡号，不是进程内重新编号 |
| `training.learning_rate` | SFT/DPO/Reward 配置类默认 2e-5；PPO 默认 1e-5 | 学习率；各示例可显式使用不同值 |
| `training.epochs` | SFT/DPO/Reward 默认 1 | 可为正小数；PPO 不使用此字段 |
| `training.batch_size` | 默认 1 | 每设备微批次大小 |
| `training.gradient_accumulation_steps` | 默认 1 | 梯度累积次数 |
| `training.max_length` | SFT/DPO/Reward 默认 512 | 训练序列长度；PPO 使用自己的 prompt 处理和 response_length |
| `training.max_steps` | SFT/DPO/Reward 默认 -1 | 正数限定训练步数；默认按 epochs |
| `training.seed` | 默认 0 | 数据与模型相关随机性；不是可恢复训练状态 |
| `training.bf16` / `fp16` | 默认 true / false | 最多开启一个；权重加载精度按阶段配置选择 |
| `training.lora` | 配置类默认 null；示例显式启用 | 省略/null/false 为全量，映射或 true 启用 LoRA |
| `output_dir` | 示例显式给路径 | 输出根目录；追加 sft/dpo 或 RLHF 各阶段目录 |

RLHF 下的字段分别写到 `training.sft`、`training.reward`、`training.ppo`。DPO 的示例学习率为 1e-5，RLHF Reward 为 1e-5、PPO 为 5e-6；这些是显式教学值，不覆盖配置类默认值的定义。

PPO 使用 total_episodes、response_length、num_ppo_epochs 等字段；不要把 SFT 的 epochs、max_steps、max_length 直接搬进 PPOConfig。所用公共类不接受的字段会报错。

## 3. 设备、精度和模型缓存

```yaml
gpus: [4, 5]
model: Qwen/Qwen2.5-7B-Instruct
```

4、5 是示例物理卡。多卡选择使用当前模型自动分配方式，不等于启动多进程 DDP，也不保证平均占用所有卡。RLHF 还需要奖励、参考、价值模型和生成缓存，不能仅按 SFT 的显存占用估算需求。

CPU 小模型验证应在每个相应阶段设置 `bf16: false`、`fp16: false`，并使用匹配的小模型、模块、长度和预算；默认 7B 示例不是 CPU 快速检查配置。

CLI/Python 的 HF ID 沿用默认 HF 缓存，本地路径直接使用。显式 `cache_dir` 调整 HF 缓存位置，显式 `local_dir` 才请求指定下载目录。网页/Hub 保留共享模型目录的配置机制。

YAML 中的模型、JSON 数据、缓存和输出路径相对于 YAML 所在目录；数据和评估注册文件内部的路径相对于注册文件。Python 直接覆盖的模型、数据和输出路径按创建实例时的工作目录解析；YAML 中未覆盖的字段保留 YAML 基准。网页按工具包根目录解析，Hub 公共模型按 Hub 根目录解析。部署与迁移示例见[相对路径指南](relative-paths.md)。

## 4. LoRA 和全量训练

```yaml
training:
  lora:
    r: 16
    lora_alpha: 32
    lora_dropout: 0.05
    target_modules: [q_proj, k_proj, v_proj, o_proj]
```

这是训练段的片段，需合并到完整配置。当前 LoRA 准备器默认 r=16、alpha=32、dropout=0.05；未指定 target_modules 时由 PEFT 根据模型处理，示例显式选 Qwen 兼容的注意力模块。

- `r` 决定低秩矩阵维度；原始权重冻结，训练新增矩阵。
- `lora_alpha` 控制适配器缩放，不是 PPO KL 系数或奖励头的权重。
- `lora_dropout` 为适配器 dropout；模块名称须与模型结构匹配。
- 奖励模型 LoRA 还保存和训练 `score` 评分头，默认 `modules_to_save=["score"]`。
- 全量训练用 `lora: null` 或 false；当前高层示例只有显式设置 LoRA 才启用，与网页默认勾选不同。

高层 YAML/Python 的 LoRA 阶段默认合并后保存，便于下一阶段加载；这与 UnlearnLLM 默认保存 adapter 的行为不同。原生 pipeline 可配置更细的 merge/adapter 选项，需保证阶段间模型格式兼容，不把未合并 adapter 目录直接当完整奖励模型或策略 checkpoint。

## 5. YAML、Python 和网页的优先级

`Config(yaml_path=...)` 读取 YAML 后逐层合并字典。只修改指定的键，列表和标量整体替换，显式的 `0`、`False`、`None` 和空列表都会保留。修改仅在内存中生效。YAML 中的相对路径以 YAML 文件所在目录为基准，Python 传入的路径以创建 `Config` 时的工作目录为基准。用 `config.to_dict()` 查看合并后的副本，创建训练器时再校验并补全默认值。

Python 显式参数 > YAML > 配置类默认值。以下示例分别调整 RLHF 三个阶段中的部分参数。

```python
from alignllm import Config, Aligner


def show_log(event):
    print(event["line"], flush=True)


config = Config(
    yaml_path="examples/train_rlhf.yaml",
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
    output_dir="outputs/rlhf_python_override",
)

aligner = Aligner(config=config)
result = aligner.train(on_event=show_log)
print(result.model_path)
aligner.close()
```

这里修改 SFT 的轮数、奖励模型的学习率和 PPO 的两个参数。各阶段的 LoRA 设置沿用 YAML。直接向 `Aligner` 传入 `SFTConfig`、`DPOConfig` 或 `RLHFConfig` 中的阶段对象仍会整体替换相应阶段。

`method` 必须与配置对象或已有 pipeline 对应；不会把 SFT 数据和参数静默转成 DPO。`aligner.config` 可检查生效配置，`save_config(path)` 保存解析结果。`reference_model` 只用于 DPO，高层 RLHF 使用 SFT 参考。

网页的“04 参数设置”是基础，RLHF 方法参数留空时继承它，填写后局部覆盖。网页 LoRA 勾选有对应继承/覆盖状态。此规则只属于网页；YAML/Python 各阶段自行补默认值，不隐含继承 SFT。

## 6. 输出目录与持久记录

```yaml
output_dir: outputs/my_rlhf
```

RLHF 输出结构：

```text
outputs/my_rlhf/
├── sft/
├── reward_model/
└── ppo/
```

单阶段 SFT/DPO 同样追加 `sft/` 或 `dpo/`。网页单阶段输出规则可能直接使用其所显示的目录，页面和日志给出的实际位置为准。

| 文件 | 含义 |
| --- | --- |
| 模型权重与 tokenizer | 默认高层 LoRA 合并产物或全量模型 |
| `training_config.yaml` | 实际解析的完整流水线、数据和模型来源，不只当前阶段 |
| `trainer_config.json` | 创建 TRL Trainer 时的实际参数，包含框架默认值 |
| `training_manifest.json` | 当前阶段输入、数据、LoRA、产物位置及 running/succeeded/failed/interrupted 状态 |
| `train.log` | Python 高层接口成功后在最后阶段目录保存的完整流水线日志 |

`TrainingResult.model_path` 指向最后阶段，`stages` 保留各阶段结果，`config_path`、`log_path` 指向持久文件。CLI 直接训练会显示日志，不能假定与 Python 一样自动生成同一 train.log；可自行重定向保留。失败时检查返回错误和实际日志/manifest，不把目录存在等同阶段成功。

默认输出冲突报错。重复实验可修改 `output_dir`；明确需要时在 YAML 使用 `output: {collision: overwrite}` 删除对应旧阶段目录。不能覆盖输入模型或其父目录，训练 CLI 没有单独的 `--overwrite`。解析/dry-run 通过不表示旧产物已被清理。

## 7. 前端、取消与进阶入口

```bash
python web_demo/server.py --host 127.0.0.1 --port 8768
```

访问 `http://127.0.0.1:8768`。启动页面不加载模型或执行训练；选择方法、数据和参数后再启动。运行期间锁定配置，支持停止，刷新只连接已有任务，不重复提交。独立页显示 AlignLLM 顶栏和中英文切换，Hub 内嵌使用 Hub 顶栏。

Python 通过 `on_event` 观察实际日志，可以在其他线程或回调中 `cancel()`，最后调用 `aligner.close()` 清理自有进程。正文只采用这些高层入口；已有原生 `pipeline.stages`、底层 runner、其他后端和启发式评估说明见[实现与历史说明](implementation-and-history.md)。
