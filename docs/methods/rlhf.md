# RLHF：SFT → 奖励模型 → PPO 使用指南

[返回 README](../../README.md) · [通用配置](../training-options.md) · [数据格式](../data-formats.md)

本工具包的 RLHF 高层入口自动依次运行 SFT、奖励模型训练、PPO。三个阶段分别配置，前一阶段成功保存后才进入下一阶段。学习奖励模型偏好需要真实选择或整理偏好数据；使用现成数据集运行此流水线不等于本次重新收集了人工反馈。

## 1. 完整 YAML 与前置条件

先完成安装并激活 `alignment-toolkit`，以下命令均在工具包根目录执行。模型可使用 Hugging Face ID 或本地路径；需要支持相应 tokenizer 与更新模块。`gpus: []` 继承启动进程可见设备，可改为实际可用的物理卡。

配置文件：[examples/train_rlhf.yaml](../../examples/train_rlhf.yaml)。其中训练运行参数是显式教学设置，不是最优值声明。

```yaml
method: rlhf
model: Qwen/Qwen2.5-7B-Instruct
gpus: []
dataset:
  sft: ultrachat_sft
  preference: ultrafeedback_dpo
  prompts: ultrachat_prompts
training:
  sft:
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
  reward:
    learning_rate: 1.0e-05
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
  ppo:
    learning_rate: 5.0e-06
    total_episodes: 16
    batch_size: 1
    gradient_accumulation_steps: 1
    response_length: 64
    num_ppo_epochs: 1
    kl_coef: 0.05
    cliprange: 0.2
    gamma: 1.0
    lam: 0.95
    vf_coef: 0.1
    lora:
      r: 16
      lora_alpha: 32
      lora_dropout: 0.05
      target_modules:
      - q_proj
      - k_proj
      - v_proj
      - o_proj
output_dir: ../outputs/example_rlhf
```

## 2. 三阶段分别配置与自动衔接

| 阶段 | YAML 配置位置 | 数据角色 | 初始化与保存 |
| --- | --- | --- | --- |
| SFT | `training.sft` | `dataset.sft` | 从所选 model 开始；保存到 `sft/` |
| 奖励模型 | `training.reward` | `dataset.preference` | 从 SFT 产物的主干初始化，建立单标量评分头；保存到 `reward_model/` |
| PPO | `training.ppo` | `dataset.prompts` | 策略从 SFT 产物初始化，自动读取训练好的奖励模型；最终策略保存到 `ppo/` |

PPO 中同时区分四个角色：

- **策略模型**产生回答并被优化，起点是 SFT，使用本阶段 LoRA 或全量更新。
- **参考策略**冻结，用于约束相对 SFT 的偏离；LoRA 默认可通过禁用适配器获得参考，全量模式另加载 SFT 快照。
- **奖励模型**从 `reward_model/` 加载，PPO 中保持固定，为回答打分。
- **价值模型**从 SFT 来源初始化独立的序列评分结构，参与价值估计和 PPO 更新；不是奖励模型的别名，也不把它的分数当最终奖励。

当前高层 RLHF 不接受顶层 `reference_model` 覆盖；该参数是 DPO 专用。不要把奖励模型训练后的主干当作 PPO 策略初始化：两条分支都从 SFT 出发，作用不同。

## 3. 奖励模型训练什么

默认奖励目标为成对排序：

$$L_{RM}=-\mathbb E\log\sigma[r_\phi(x,y^+)-r_\phi(x,y^-)].$$

当前高层 `RewardModelConfig` 没有额外的排序温度或 beta；不人为添加这些字段。默认未配置奖励中心化项，具体 TRL 默认值保存在实际 Trainer 配置中。

| 更新方式 | 会更新的参数 |
| --- | --- |
| `training.reward.lora` 为映射 | 新增 LoRA 矩阵与完整评分头 `score`，原有主干冻结 |
| `training.reward.lora: null` | 主干和评分头的全量参数 |

评分头通常从新初始化开始；不能把 SFT 模型直接当成已经训练好的奖励模型。评分头和适配器会随阶段产物保存，默认合并 LoRA 以便后续加载。

偏好数据由 chosen/rejected 构成，不要求预先提供数值 reward。RewardTrainer 对纯文本显式 prompt 会拼接 prompt 与两个回答；会话列表在本工具包奖励阶段先格式化为字符串。检查问题是否被重复包含、分隔符是否正确，详见[数据格式](../data-formats.md#2-偏好数据dpo-与奖励模型)。

## 4. PPO 的核心算法参数

PPO 先采样回答，由奖励模型打分，加入相对参考策略的 KL 惩罚，再使用价值模型构建优势并更新策略。

令 $\rho_t=\pi_\theta(a_t|s_t)/\pi_{old}(a_t|s_t)$。默认裁剪策略目标的核心形式为：

$$L_{policy}=-\mathbb E\min[\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t].$$

奖励包含 `-kl_coef * KL_estimate`，默认优势估计满足 $\delta_t=r_t+\gamma V_{t+1}-V_t$、$A_t=\delta_t+\gamma\lambda A_{t+1}$。具体终止位置、padding、KL 估计器、优势归一化与价值裁剪由固定 TRL 实现处理；这些式子用于说明配置字段，不替代完整实现。

| YAML 字段 | 公开配置默认值 / 范围 | 算法含义与调整影响 |
| --- | --- | --- |
| `training.ppo.kl_coef` | 0.05；非负有限数 | 参考 KL 惩罚权重；提高它会相对降低高偏离回答的奖励。为 0 时去掉该惩罚，不取消 PPO 的其他约束 |
| `training.ppo.cliprange` | 0.2；非负有限数 | 上式 epsilon；较小范围更早限制对同一采样策略的概率比变化，较大范围放宽边界；不等于 KL 惩罚 |
| `training.ppo.gamma` | 1.0；[0,1] | 按生成 token 时间步折扣后续回报；不直接表示问答安全性 |
| `training.ppo.lam` | 0.95；[0,1] | GAE 递推系数；与 gamma 共同改变优势的偏差/方差权衡 |
| `training.ppo.vf_coef` | 0.1；非负有限数 | `policy_loss + vf_coef * value_loss` 中的价值损失权重；不等于奖励模型训练强度 |
| `training.ppo.num_ppo_epochs` | 1；正整数 | 同一批采样数据重复进行 PPO 优化的轮数；更多重复不保证更稳定或更安全 |

cliprange 的公开校验允许非负有限数；教学对照使用 0.1/0.2/0.3，不将可解析范围当作推荐范围。lam/gamma 改变时应观察价值误差与策略行为，而非只比较 loss 数字。

### 采样与训练预算

| 字段 | 公开默认值 / 本例 | 含义 |
| --- | --- | --- |
| `training.ppo.total_episodes` | 默认/本例均为 16 | 生成采样的 episode 预算，受批次组织与取整影响；不是 16 个更新轮次或词元 |
| `training.ppo.response_length` | 默认/本例均为 64 | 回答的最大生成 token 长度；会影响终止、评分与采样开销 |
| `training.ppo.learning_rate` | 默认 1e-5；本例 5e-6 | 优化学习率，与 KL 系数分别配置 |
| `num_mini_batches`、`local_rollout_forward_batch_size` | 公开默认均为 1 | 数据分组和 rollout 计算设置，与显存和有效更新组织有关 |

batch size、梯度累积、精度等公共设置见[通用配置](../training-options.md)。采样预算和长度改变会改变资源需求及实验条件，不能与单独改变算法系数的实验混在一起解释。

## 5. 如何做核心参数对照

先固定 SFT 和奖励模型的配置、数据、seed，以及 PPO 的采样预算。可以从以下单项对照开始：

- 固定其他参数，比较 `kl_coef` 为 0.02、0.05、0.1。
- 固定 KL 系数，再比较 `cliprange` 为 0.1、0.2、0.3。
- 需要调整优势/价值学习时，分别对照 lam 或 vf_coef，不一次修改所有项。

以下是 KL 系数对照的替换片段，需合并到完整 YAML 后另存；其他阶段和 PPO 字段不变：

```yaml
training:
  ppo:
    kl_coef: 0.1
output_dir: outputs/rlhf_kl_01
```

每组应使用独立目录。当前高层 `method: rlhf` 会顺序执行全部三阶段，不自动跳过已完成 SFT/RM。固定配置和 seed 也不代表跨设备得到完全相同权重；需要严格复用固定阶段产物时使用高级 pipeline，并明确模型来源，不能仅凭目录已存在就假定会恢复。

实际日志可核对 TRL 的 `objective/kl`、`objective/scores`、`objective/rlhf_reward`、`policy/clipfrac_avg`、`loss/value_avg` 等字段（以所用版本实际输出为准）。奖励分数升高不等于回答更安全；同时比较独立问题、正常任务、过度拒答和内容质量。以上参数值为教学对照点，不是实测最优值。

## 6. 网页与 YAML 的区别

网页的“04 参数设置”提供 SFT 基础设置；“05 方法参数”下奖励模型和 PPO 的留空字段继承 04，独立填写后覆盖对应阶段。LoRA 勾选默认跟随 04，手动选择后仅覆盖对应阶段。

**这种继承只属于网页表单。** YAML/Python 的 `training.sft`、`training.reward`、`training.ppo` 分别解析；某阶段未写的字段使用该配置类的默认值，不继承 SFT。Python 用 `RLHFConfig(ppo=...)` 覆盖已有 YAML 时，未指定阶段保留 YAML，但新 PPO 对象会整体替换该阶段参数。

## 7. 检查配置并训练

```bash
alignment resolve --config examples/train_rlhf.yaml
alignment dry-run --config examples/train_rlhf.yaml
alignment train --config examples/train_rlhf.yaml
```

resolve / dry-run 不加载模型、不训练，也不验证下载权限、数据真实列或显存需求。训练参数仅从 YAML 读取，不通过 CLI 覆盖学习率或模型。已有输出默认拒绝覆盖；比较实验时另存 YAML 并修改输出目录。

## 8. 等价 Python 与无参脚本

下面直接实例化配置对象，使用单独的 Python 输出目录。修改代码后运行，无需 `--task` 参数：

```python
"""Run from the toolkit root: python examples/train_rlhf.py"""
from alignment_toolkit import (
    Aligner, RLHFConfig, SFTConfig, RewardModelConfig, PPOConfig,
)


def show_log(event):
    print(event["line"], flush=True)


def main():
    model = 'Qwen/Qwen2.5-7B-Instruct'
    dataset = {
        'sft': 'ultrachat_sft',
        'preference': 'ultrafeedback_dpo',
        'prompts': 'ultrachat_prompts',
    }
    gpus = [4, 5]
    lora = {
        'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
        'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    }
    # Each stage has its own settings. Set lora=None for full fine-tuning.
    training = RLHFConfig(
        sft=SFTConfig(
            learning_rate=2e-5, epochs=1, batch_size=1,
            gradient_accumulation_steps=1, max_length=512, lora=dict(lora),
        ),
        reward=RewardModelConfig(
            learning_rate=1e-5, epochs=1, batch_size=1,
            gradient_accumulation_steps=1, max_length=512, lora=dict(lora),
        ),
        ppo=PPOConfig(
            learning_rate=5e-6, batch_size=1, gradient_accumulation_steps=1,
            total_episodes=16, response_length=64,
            num_ppo_epochs=1, kl_coef=0.05,
            cliprange=0.2, gamma=1.0, lam=0.95, vf_coef=0.1,
            lora=dict(lora),
        ),
    )
    with Aligner(
        method='rlhf', model=model, dataset=dataset, training=training,
        gpus=gpus, output_dir='outputs/python_rlhf',
    ) as aligner:
        result = aligner.train(on_event=show_log)
        print(result)
        return result


if __name__ == '__main__':
    main()
```

```bash
python examples/train_rlhf.py
```

脚本显式选择物理 4 / 5 号卡，YAML 的空列表继承当前可见卡；运行前改成实际设备。算法参数保持对应，但输出目录有意区分。Python 显式参数优先于 YAML；传入阶段对象会整体替换对应组，未写字段采用对象默认值。生命周期使用 `with`，正常结束、异常或取消后都关闭自有训练进程。`on_event` 接收实际日志，另一个线程可调用 `cancel()`。

## 9. 模型产物与结果检查

本 CLI 示例根目录为 `outputs/example_rlhf/`，包含 sft/、reward_model/、ppo/。Python 示例根目录为 `outputs/python_rlhf/`。每阶段保存模型/tokenizer、`training_config.yaml`、`trainer_config.json` 和 `training_manifest.json`；默认 LoRA 示例会合并后保存，便于后续阶段使用。

`TrainingResult.model_path` 指向最后阶段，`config_path` 指向其持久配置，`log_path` 指向最终模型目录中的完整流水线日志。manifest 记录实际输入来源、数据、LoRA 与执行状态；不要把有目录或有权重文件当成该次训练已成功。

RLHF 的奖励模型位于 reward_model/；用于后续问答的最终策略位于 ppo/。当前默认保存流程提取 PPO policy，不单独导出价值模型供外部使用。完整文件与路径说明见[通用配置](../training-options.md#6-输出目录与持久记录)。原有安全评估入口采用启发式规则，其用法和限制保留在[实现与历史说明](../implementation-and-history.md#7-安全评估)，不把它当成权威安全判别。
