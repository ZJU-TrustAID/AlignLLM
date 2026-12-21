# Alignment 独立 Demo

在工具包根目录执行：

```bash
bash setup.sh
conda activate alignllm
python web_demo/server.py --port 8768
```

打开 `http://127.0.0.1:8768`。可使用 `--host`、`--port`，旧 `python docs/server.py` 入口保留兼容。启动服务不加载模型，点击开始训练才创建训练 worker。

「运行设备」按服务的 `CUDA_VISIBLE_DEVICES` 限制列出可选显卡；不勾选时继承服务设置，并不表示禁用 GPU。Apple Silicon 上可选择 `auto`、`mps` 或 `cpu`。`auto` 在 MPS 不可用时回退到 CPU；手动选择 `mps` 则会报错。MPS 训练采用单设备 FP32，仍属实验性功能，建议先以小模型和小批量验证内存及算子兼容性。

独立页显示标题、重置和中英文切换，Hub 内嵌隐藏独立顶栏。刷新恢复输入与配置并查询原训练任务，不自动重提。运行中禁止重置，停止训练与清空日志分别操作。退出服务会清理它拥有的训练进程组。

主体保留 SFT、DPO、RLHF 训练工作台。RLHF 按 SFT、奖励模型、PPO 顺序执行；网页、CLI/Python 均可独立配置每一阶段参数。网页 04 配置 SFT，05 分别配置奖励模型与 PPO；各阶段 LoRA 使用勾选框，默认跟随 04；手动勾选或取消后仅覆盖对应阶段，也可分别填写 LoRA 参数。输出目录下分别保存 sft/、reward_model/、ppo/。完整说明见 [四部分使用指南](../docs/usage.md)。


训练的命令行/Python 示例与各阶段配置记录见 [三种训练使用渠道](../docs/three-channel-usage-record.md)。


各方法的 YAML、算法参数和模型衔接见 [SFT](../docs/methods/sft.md)、[DPO](../docs/methods/dpo.md)、[RLHF](../docs/methods/rlhf.md)，数据准备见[数据格式指南](../docs/data-formats.md)。
