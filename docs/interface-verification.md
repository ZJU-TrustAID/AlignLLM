# Alignment 公共接口与独立 Demo 验证

日期：2026-12-09。本次复用原 AlignmentExperiment / TRLRunner，不增加第二套训练算法。

## 实现

- 显式 method 的 Aligner，SFTConfig / DPOConfig / RLHFConfig，以及 RLHF 内部 RewardModelConfig / PPOConfig。配置对象不导入模型依赖。
- 支持 YAML、Python 字典、显式参数；显式参数覆盖 YAML，阶段对象整体替换该阶段参数。RLHFConfig 未指定的阶段继承 YAML；没有 YAML 时补相应默认值。
- 方法/配置类、数据类型、artifact 引用、GPU 列表、阶段名称和输出路径校验；方法切换与旧 pipeline 冲突明确报错。
- 训练 CLI 只接受 --config；resolve/dry-run 为不加载模型的辅助检查，既有 evaluate 保留。
- 受管训练 worker 支持实际日志回调、cancel、with/close、回调异常和 Ctrl+C 清理；结果是各阶段产物/配置/日志路径。
- 模型权重按各阶段 bf16/fp16 设置选择精度；原固定 BF16 的默认行为保留。无 LoRA 时不执行 adapter 合并；PPO 无独立 reference、也无 LoRA 时使用 SFT policy 快照作为冻结参考。
- 默认非网页使用 HF 缓存，显式 local_dir 才下载到指定目录；网页/Hub 的共享目录与旧目录复用保持。
- 模型和数据相对路径在进入 worker 之前解析；保存配置包含展开的数据定义，跨目录可重载。输出默认拒绝覆盖；显式 overwrite 不能覆盖输入模型目录或其父目录。
- 独立 web_demo/server.py 复用 docs/server.py，顶栏/重置/语言与幻觉一致，Hub 内嵌隐藏顶栏；刷新恢复参数并重连任务，不自动提交。
- RLHF 网页补充奖励模型学习率/轮数/batch 与 PPO 学习率；奖励字段留空时继承公共参数。
- 终端阶段信息固定英文，HTTP 翻译独立；网页中英文行为保留。

## 验证范围

最终 **113 passed**，未跳过测试；将后台线程异常设为测试失败。

Python 回归覆盖原配置、Hub、输出路径、共享 HF 目录、语言与服务管理，以及新增高层 API。

真实 CPU 微型 GPT2/WordLevel tokenizer 端到端：

1. SFT 一步训练、保存和返回产物。
2. DPO 一步训练、保存和返回产物。
3. RLHF 完整执行 SFT → 奖励模型 → PPO，分别生成三个 checkpoint。
4. 取消和日志回调异常后 worker 退出。

这些测试使用本地生成模型/JSONL、CUDA_VISIBLE_DEVICES 为空，没有下载模型权重或执行真实大模型训练；不代表大模型训练效果或所有模型架构兼容性验证。

浏览器使用真实临时服务、mock 训练请求，未触发训练：

- console.browser.cjs：中英、独立/代理，三种方法、参数、待提交/开始/停止/失败/重新提交、数据保留与窄屏。
- standalone.browser.cjs：独立顶栏、重置、模型/参数/GPU/方法刷新恢复、运行任务重连不重提、运行中禁止重置、Hub iframe 隐藏顶栏、移动端。
- 启动服务不加载权重；新入口从外部工作目录使用绝对脚本路径也能启动。

页面保留原 CSP；初始化代码放在单独 console-state.js，未开放 inline-script。Hub iframe 检查使用与 Hub 相同的 frame-ancestors 改写。

## 使用入口

标准独立入口：

```bash
conda activate alignllm
python web_demo/server.py --port 8768
```

默认端口 8768，旧 docs/server.py 保留。独立预览已启动在 8768；临时浏览器验证服务位于 18768。

示例：examples/train_sft.yaml、train_dpo.yaml、train_rlhf.yaml 均通过配置解析；examples/train_python.py 在用户明确模型/数据/GPU 后可执行真实训练。


## 2026-12-09：三种训练使用渠道与持久运行配置

本轮仅处理环境/训练入口核对、Python 示例、训练参数与产物记录、独立前端验证及文档；评估实现和入口未修改。

- 新增 `examples/train_sft.py`、`train_dpo.py`、`train_rlhf.py`，均直接在代码中配置、无需命令行参数，并使用实例化与 try/finally 关闭。
- 每阶段持久保存 `training_config.yaml`、实际创建的 TRL `trainer_config.json` 和 `training_manifest.json`，记录参数覆盖、实际模型输入、数据源、LoRA 和输出路径。显式下载到本地的模型记录其实际本地路径，同时保留原仓库来源。
- Python TrainingResult 的 config_path、log_path 指向最终模型目录；成功后清理私有临时传递目录，失败时保留原错误和可用日志。
- 默认全量 PPO 的冻结参考改为 SFT 产物；显式参考配置仍按用户选择使用。真实 CPU 小模型 RLHF 与单独运行器检查验证了模型加载路径和 manifest 一致。
- 显式 HF local_dir 与本地模型目录同样受到输出覆盖保护；覆盖检查先于删除、依赖导入和下载。

完整测试：**129 passed，无跳过项**，命令使用 pytest 线程异常作为错误。包含本地随机小模型 SFT/DPO 单步训练、SFT→Reward Model→PPO 完整流水线、取消与回调异常清理、覆盖优先级、配置重载、失败与中断记录、示例脚本调用及关闭、setup.sh 的 fake-conda 新建/复用/失败检查。未安装或更改用户 Conda 环境，也未启动大型 GPU 训练。

浏览器检查：Playwright `tests/console.browser.cjs` 的中英文、独立/Hub 代理模式全部通过；Puppeteer `tests/standalone.browser.cjs` 的标题/语言、表单/GPU恢复、任务重连、重置、Hub顶栏隐藏和移动端检查全部通过。训练接口在这些检查中由受控响应模拟，不触发 GPU 任务。专用测试服务仅监听本机 18768，验证结束后停止。

文档入口：[三种训练使用渠道记录](three-channel-usage-record.md)。
