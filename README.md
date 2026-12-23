# HPC_Project_PushT

26Fall HPC final project · PushT 异构流式控制

**[先读实验交接文档](HANDOFF.md)** · [PDF](docs/Handoff.pdf) · [独立测试表](results/architecture_ablation.csv) · [视觉诊断](results/visual_D1.csv) · [同场视频](media/V6_CNN16_State8.mp4)

当前版本冻结于 2026-12-23 14:03（北京时间）。I-MR2 的状态输入独立测试成功率为 87.88%。视觉方向仍在训练，R2 第 20 轮 EMA 开发集为 25.63%。二者的输入、训练进度和评估集均不同。

## 快速验证

GitHub 中的 D2 数组使用无损压缩。先运行 restore_data.py 解压并检查哈希。完整 ZIP 已含解压后的数组。

在独立工作目录内使用 Linux、Python 3.11。原训练环境用 PyTorch 2.8.0 + CUDA 12.8。只做数据检查可仅安装 NumPy。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python restore_data.py
python smoke_handoff.py --data-only
python smoke_handoff.py
```

最后一步用 CPU 在开发场景 200008 各跑 8 步，不写入训练结果。只加载来自可信来源并已核验的 PyTorch 文件。完整性检查可运行 `shasum -a 256 -c SHA256SUMS`。如需生成训练图像，先确认磁盘空间充足，再运行 `python vision_data.py 128 D1`。仅做回放不需要生成图像缓存。

## 文件入口

- 数据与评估划分在 `data/`、`dataset_audit/`、`seeds/`。视觉验收记录在 `archive/vision_checks/`。
- 训练从 `fit.py` 进入，采样与优化见 `engine.py`。网络见 `network.py`、`visual6.py` 和 `hybrid_pusht/core.py`。
- 闭环推理见 `roll.py`，评估见 `evaluate6.py`。反事实与探针见 `vision_diag.py`，配对统计见 `paired6.py`。
- `runs/` 含精选权重及逐组记录，`results/` 含汇总。原始进度表由后台定期刷新，单组最新数字以对应目录的逐场景 CSV 为准。
- `history/` 为 V4、V5 的历史材料，`media/` 为视频和测量数据。旧版说明中的文件路径以旧版运行环境为准。
- `EXPERIMENT_SPEC.md` 是最初方案。后续调整见交接文档。调度脚本依赖原集群目录和设备配置，复现单组无需启动队列。

此快照不含服务器登录配置、优化器断点或在线队列状态。参考环境许可证见 [reference/LICENSE](reference/LICENSE)。该许可证仅针对相应上游实现，数据与模型应分别核对来源及使用条件。
