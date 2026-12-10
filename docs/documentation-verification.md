# AlignLLM 文档与示例核对记录

日期：2026-12-10。

## 本次内容

- 重写中文 README 并补充英文 README，按安装、方法、CLI、Python、前端、产物和仓库导航组织。
- SFT、DPO、RLHF 三份方法指南，均配套完整 YAML、算法参数解释、对照实验片段、无参 Python 示例和产物说明。
- 通用训练配置与优先级、数据格式与模板说明。
- RLHF YAML/Python 示例显式写出原已支持的 cliprange、gamma、lam、vf_coef 默认值，未改变其配置语义。
- 三份本地数据配置和每种数据两条教学样本。
- 原 README 保留为 [实现与历史说明](implementation-and-history.md)。

## 核对依据

公共字段、类型与默认值对照 `configs.py`、`public_config.py`；模型衔接、数据处理、LoRA 和保存方式对照 `trl_runner.py`；产物与持久日志对照 `aligner.py` 和 `training_artifacts.py`。算法说明还核对当前训练依赖固定的 TRL 0.24 中 SFT、DPO、Reward 和 PPO 实现。

特别说明了：默认 messages/text SFT 并非 assistant-only；DPO beta 与参考策略；奖励模型的评分头/LoRA 更新；PPO 的四个模型角色、KL 惩罚、概率比裁剪、GAE 和价值权重；网页继承规则与 YAML/Python 的独立默认值；默认高层 LoRA 合并保存。

## 已执行验证

| 检查 | 结果 |
| --- | --- |
| 现有及本地数据训练 YAML | 6 份由真实解析器通过 |
| 指南完整 YAML 与实际文件一致 | 4 个完整代码块通过 |
| CLI 示例参数语法 | 25 条通过 |
| Python 示例 | 6 个代码块及三个无参脚本，合计 9 次模拟训练入口通过；使用真实 Aligner 构造与配置解析 |
| 本地数据 | 实际 JSON loader 与 SFT/偏好/PPO 准备器覆盖 5 个数据角色；prompt 编码使用模拟 tokenizer，无模型推理 |
| 参数对照片段 | DPO beta、full 模式显式参考与 PPO KL 覆盖通过真实解析器 |
| 本地链接、Markdown 锚点、shell/Python/JSONL 语法 | 通过 |
| 现有回归测试 | 129 passed，无跳过；包含已有 CPU 小模型训练和进程测试 |

文档示例验证没有下载远端数据、加载 7B 权重或启动大型训练。新的本地数据各两条样本，只用于格式与流程，不是安全效果 benchmark。参数对照值是教学实验点，不是实测最优参数；正文未填入假定的效果指标。


演示风格更新：三个无参脚本与当前文档示例采用 `with` 和命名日志函数，不使用 try/finally 或 lambda；文档解析、模拟调用和数据检查重新通过。7 项产物/脚本生命周期回归通过，包括训练异常时自动关闭的检查。
