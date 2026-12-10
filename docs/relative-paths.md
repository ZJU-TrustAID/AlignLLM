# 相对路径、阶段产物与 Hub 部署

安装依赖并准备所选模型、数据后，代码和配置不必写死某台服务器的目录。程序会在入口处自动解析资源位置。继续使用 HF 默认模型和数据时，框架自动获取并复用缓存，不需要填写下载后的本地路径。

## 解析基准

| 入口 | 路径基准 |
| --- | --- |
| CLI 训练／评估 YAML | YAML 所在目录 |
| 数据或评估注册文件内部的路径 | 注册文件所在目录；实验 YAML 的覆盖项按实验 YAML 目录 |
| Python 配置字典、直接传入模型／数据／输出参数 | 创建 `Aligner` 时的工作目录 |
| Python YAML 与显式参数混用 | YAML 未覆盖字段按文件目录；显式覆盖路径按实例创建目录 |
| 独立页和 Hub 内嵌页的本地资源 | Alignment 工具包根目录 |
| Hub 公共模型配置 | Hub 根目录，解析后传给工具包 |

模型、DPO 参考模型、JSON／JSONL 数据、HF 缓存、显式下载目录、阶段输出及评估数据按上述规则处理。HF ID 如 `Qwen/Qwen2.5-7B-Instruct` 保留仓库 ID；本地模型建议以 `./` 或 `../` 开头。缺失的明确本地模型不会转为仓库下载。

CLI 训练仍只接受 YAML；评估 CLI 的 `--model` 覆盖值按执行时的工作目录处理。HF 默认缓存方式不变；显式 `local_dir` 才请求物化到指定位置。网页／Hub 自动定位独立工具包或 Hub 共享的 `models/`，继续复用完整模型快照。

## 本地部署示例

```text
AlignLLM/
├── models/base-model/        # 模型权重与 tokenizer
├── examples/
│   ├── data/
│   │   ├── instruction.jsonl
│   │   ├── preference.jsonl
│   │   └── prompts.jsonl
│   └── local/
│       ├── train_sft.yaml
│       ├── train_dpo.yaml
│       └── train_rlhf.yaml
└── web_demo/server.py
```

工具包附带少量数据格式示例，用于理解流程；完整实验应替换为实际数据。三份本地模板使用 `../../models/base-model` 定位基座模型：

```bash
alignment dry-run --config examples/local/train_sft.yaml
alignment train --config examples/local/train_sft.yaml
alignment train --config examples/local/train_dpo.yaml
alignment train --config examples/local/train_rlhf.yaml
```

三个命令按需要分别运行，输出位于工具包的 `outputs/local_model_sft/`、`outputs/local_model_dpo/`、`outputs/local_model_rlhf/`。模型规模、设备、精度和各阶段参数需与运行环境匹配。

Python 可读取相同 YAML：

```python
from alignment_toolkit import Aligner

def show_log(event):
    print(event["line"], flush=True)

with Aligner(config="examples/local/train_rlhf.yaml") as aligner:
    result = aligner.train(on_event=show_log)
    print(result)
```

显式 `output_dir="./outputs/another_run"` 覆盖值使用实例创建时的工作目录。原有“显式参数 > YAML > 默认值”、阶段对象整体替换和网页空白参数继承规则继续适用。

## 独立前端与 Hub

```bash
python web_demo/server.py --port 8768
```

网页模型填写 `./models/base-model`，本地数据填写 `./examples/data/instruction.jsonl` 等路径，自定义输出填写 `./outputs/web_run`。这些值均按工具包根目录解析，后端生成给训练子进程的配置已经包含确定的资源位置。

Hub 集成布局可以是：

```text
trustllm/
├── hub/
├── models/base-model/
└── AlignLLM/                # 目录可改名，保留 chapter.yaml
```

安装 `setup.sh` 声明的环境，将工具包放入 Hub 扫描范围后重启 Hub。默认扫描根目录及直接子目录，其他位置通过 `chapter_dirs` 指定。

Hub 公共模型填写 `models/base-model`；内嵌训练页填写 `../models/base-model`。后端先按工具包根目录解析网页模型，再向 Hub 同步环境。JSON 数据字段也按工具包目录解析，不受 Hub 生成配置的会话目录影响。

独立前端的文档和训练功能使用仓库内部文件。根工程的一键更新脚本属于可选集成功能，单独 clone 时未提供该脚本会返回不可用信息，不影响训练或文档访问。

## 移动训练目录

新保存的 `training_config.yaml`、`training_manifest.json` 中的资源引用使用相对于文件目录的路径。RLHF 保留逻辑阶段引用：奖励模型从 SFT 产物初始化，PPO 从 SFT 产物初始化策略并读取奖励模型产物。

```text
outputs/local_model_rlhf/
├── sft/
├── reward_model/
└── ppo/
```

移动整个部署并保持模型、数据、输出间的目录关系后，可以重新加载模型与配置进行评估。保存的配置描述完整流水线；重新执行 `train` 会运行该流水线，不表示自动从某阶段或优化器状态继续训练。

默认示例的 LoRA 合并设置保持不变；未合并 adapter 的本地基座记录也保存为相对路径，并由工具包加载器按 adapter 目录解析。单独移动 adapter 时仍需保留对应基座模型，或重新指定其位置。

`trainer_config.json` 和日志可以记录实际运行时的完整路径。旧产物中的失效绝对路径不会自动修复；迁移时需重新指定外部资源。浏览器曾缓存的旧绝对路径需重新填写，移动服务后需重启。

安全评估继续使用现有的拒答关键词启发式；路径修改不改变其评分规则。
