# AlignLLM: Safety Alignment for Large Language Models

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-167E82)](LICENSE)

[中文版](README.md)

`AlignLLM` accompanies the safety alignment section of the open textbook 《可信大模型 · 模型篇》. It supports SFT, DPO, and an SFT -> reward model -> PPO RLHF pipeline, with consistent model, data, stage configuration, and artifact handling.

- **Programmatic use:** run real training through YAML-based commands or Python, inspect stage logs, and save models and effective configurations.
- **Interactive workbench:** select methods, configure models, GPUs and data, start or stop training, and inspect logs and artifacts. Opening the page does not load models; there is no preset training replay.

The default backend is Hugging Face TRL. These algorithms provide optimization mechanisms; safety behavior depends on data standards, the initial model, and training choices. Completion or higher reward does not establish that a model meets safety requirements.

## Installation

Install Git and Conda first. The toolkit requires Python 3.10 or newer. Run the following commands in a terminal.

```bash
git clone https://github.com/ZJU-TrustAID/AlignLLM.git
cd AlignLLM
bash setup.sh
conda activate alignllm
```

The script creates or reuses a Python 3.11 environment, installs PyTorch and the default TRL dependencies with pip, and checks the environment. Installation and opening the workbench do not require CUDA. The script does not train or download weights. On Apple Silicon, choose `auto`, `mps`, or `cpu` in the workbench. MPS training is experimental and depends on PyTorch, model compatibility, and available unified memory. GPU training requires a compatible NVIDIA driver and enough memory. The frontend needs neither Node.js nor a build step. The default training dependency pins TRL 0.24; other backend installation options are retained in the [implementation reference](docs/implementation-and-history.md).

Models may be Hugging Face IDs or local directories. CLI/Python use the HF cache; web/Hub configurations retain shared model directories. See [common training options](docs/training-options.md) for devices, precision, paths, and outputs.

Local models, JSON data, caches and output locations support relative paths. Saved stage configurations and local model references remain portable when their directory relationships are preserved. HF models and datasets retain automatic retrieval and caching. See the [relative-path deployment guide](docs/relative-paths.md).

## Supported Training Methods

| Method | `method` | Data | Python configuration | Guide |
| --- | --- | --- | --- | --- |
| SFT | `sft` | Instruction/conversation and answers | `SFTConfig` | [Supervised fine-tuning](docs/methods/sft.md) |
| DPO | `dpo` | Chosen/rejected pairs for the same prompt | `DPOConfig` | [Direct preference optimization](docs/methods/dpo.md) |
| RLHF | `rlhf` | Instruction, preference, and prompt data | `RLHFConfig` | [SFT -> reward model -> PPO](docs/methods/rlhf.md) |

Each guide centers on complete YAML, explaining algorithm settings, defaults, permitted values, adjustment effects, Python equivalents, and outputs. SFT covers supervision and data format; DPO covers beta and references; RLHF covers stage transitions, KL, clipping, advantage estimation, and value learning.

## Programmatic Use

### Command-line training

Training settings come exclusively from YAML. Edit the model, data, visible GPUs, parameters, and output directory, then choose one workflow:

```bash
alignment train \
    --config examples/train_sft.yaml
alignment train \
    --config examples/train_dpo.yaml
alignment train \
    --config examples/train_rlhf.yaml
```

Complete configurations: [SFT](examples/train_sft.yaml), [DPO](examples/train_dpo.yaml), [RLHF](examples/train_rlhf.yaml). For example, the DPO-specific setting is:

```yaml
training:
  beta: 0.1
```

This is a fragment; the complete file also supplies models, preferences, and runtime settings. RLHF uses separate `training.sft`, `training.reward`, and `training.ppo` sections.

Inspect configuration without training:

```bash
alignment resolve \
    --config examples/train_rlhf.yaml
alignment dry-run \
    --config examples/train_rlhf.yaml
```

Resolve expands the configuration; dry-run also reports stage count. Neither validates remote dataset columns, access permissions, or memory requirements. Training does not accept CLI overrides such as `--model` or `--learning-rate`. The terminal shows real stages and artifact paths. Existing outputs are rejected by default.

### Python API

Use `Config(yaml_path="examples/train_sft.yaml")` to load the YAML unchanged. Pass only the fields you want to override in the same call.

Each example runs independently. Choose one and adjust the GPU indices to match your system. Use `gpus=[]` to inherit the visible devices.

#### SFT

Only the LoRA rank `r` changes within the LoRA settings. The other LoRA values come from the YAML.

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

Use `beta` to tune preference optimization. To continue from SFT, set `model` to the `result.model_path` returned by the SFT run.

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

Override the SFT epoch count, the reward model learning rate and two PPO settings. Each stage keeps its LoRA configuration.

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

#### Standalone scripts

Passing a stage object directly to `Aligner(training=...)` still replaces that entire stage. See [configuration precedence](docs/training-options.md#5-yamlpython-和网页的优先级).

Three scripts take no runtime arguments; edit the code before running:

```bash
python examples/train_sft.py
python examples/train_dpo.py
python examples/train_rlhf.py
```

These scripts explicitly use LoRA and GPUs 4 / 5; change the devices to your own. Full examples are linked from the [SFT](docs/methods/sft.md), [DPO](docs/methods/dpo.md), and [RLHF](docs/methods/rlhf.md) guides. [Local teaching data and YAML](docs/data-formats.md#4-本地-jsonjsonl-的完整配置) illustrate the supported formats.

## Interactive Workbench

```bash
python web_demo/server.py --port 8768
```

Open <http://127.0.0.1:8768>. `--host` and `--port` change listening settings, for example `python web_demo/server.py --port 8769`. The standalone AlignLLM header provides reset and Chinese/English controls; an embedded page uses the Hub header.

Select SFT, DPO, or RLHF, configure environment, data, parameters, and output, then start training. Tasks can be stopped. Refresh restores the form and reconnects without resubmitting training. Logs and artifacts reflect actual execution.

For RLHF, the web form's “04 Parameter Settings” provides defaults for blank reward/PPO fields in method settings. Explicit values override the corresponding stage. LoRA uses checkboxes. **This inheritance is specific to the web form:** YAML/Python stages independently use their configuration class defaults.

See the [demo guide](web_demo/README.md) and [workbench notes](docs/training-options.md#7-前端取消与进阶入口).

## Workflow and Model Artifacts

RLHF runs and saves:

```text
<output-directory>/
├── sft/           # supervised model
├── reward_model/  # trained reward model
└── ppo/           # final response policy
```

The SFT model initializes both the reward model backbone and PPO policy. PPO loads the separately trained reward model for scoring; that model is not the response policy. Reference and value models have distinct roles, described in the [RLHF guide](docs/methods/rlhf.md#2-三阶段分别配置与自动衔接).

Single-stage CLI/Python outputs also append `sft/` or `dpo/`, for example `outputs/example_sft/sft/`. High-level LoRA examples merge adapters before saving; full tuning saves a full model. Each stage records:

| File | Purpose |
| --- | --- |
| Model weights and tokenizer | Actual training artifacts |
| `training_config.yaml` | Complete effective pipeline configuration |
| `trainer_config.json` | Instantiated TRL Trainer arguments and defaults |
| `training_manifest.json` | Stage status, model/data lineage, update strategy, and paths |

Python returns `TrainingResult`: `model_path` points to the final model, `stages` lists stage outputs, and `config_path` / `log_path` point to durable configuration and full-run logs in the last model directory. A directory's existence does not establish successful training; inspect manifests and logs.

Compare the initial and trained models on independent questions with fixed templates and decoding settings. Check ordinary tasks and over-refusal alongside safety behavior. Loss, preference reward, and simple refusal counts do not replace safety evaluation. The existing heuristic evaluation entry point and limitations remain documented in the [implementation reference](docs/implementation-and-history.md#7-安全评估).

## Repository Guide

| Path | Contents |
| --- | --- |
| `src/alignllm/` | Public API, configuration, data, training, and artifact records |
| `examples/train_*.yaml`, `examples/train_*.py` | Complete configurations and argument-free Python examples |
| `examples/data/`, `examples/train_*_local.yaml` | Two records per role and complete local-data configurations; teaching examples only |
| `docs/methods/` | SFT, DPO, and RLHF usage and algorithm settings |
| `docs/training-options.md`, `docs/data-formats.md` | Common settings, paths, and data formats |
| `web_demo/`, `docs/static/` | Standalone launcher and training frontend |
| `tests/` | Configuration, real tiny-model training, processes, artifacts, and frontend regression |

Detailed guides currently use Chinese. Further entry points are in the [usage guide](docs/usage.md), [three-channel record](docs/three-channel-usage-record.md), and [implementation reference](docs/implementation-and-history.md).

See the [documentation verification record](docs/documentation-verification.md) for the checks performed and their limits.

## License

Unless otherwise noted, the code is distributed under the [Apache License 2.0](LICENSE). Third-party code, models and datasets retain their own licenses.
