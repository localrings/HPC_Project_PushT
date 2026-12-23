# PushT · 用一个 Transformer 选边和推动

[课程任务书](docs/HPC-Assignment.pdf) · [交付清单](docs/CHECKLIST.md) · [方法与复现](docs/HANDOFF.md) · [15 组独立测试](results/all_models.csv) · [权重](models/)

在 PushT 中，推杆要把 T 形物体推到绿色目标上。**I-MR2 在 200 个未参与选模的场景中成功 1,406 / 1,600 次（87.88%）**。每个场景采样 8 次，全部计分。一次尝试最多 300 步，覆盖率须严格超过 95%。

![I-MR2 在同一次采样中完成两个场景，在第三个场景超时](docs/rollouts.png)

灰线是初始位姿，蓝线是推杆路径，深色 T 是最后一步执行前的位姿。峰值覆盖率按执行后状态统计。三个场景均取第 1 次采样。[逐步动作和状态](results/examples.csv)

**失败在哪里？** 在 710006 中，第 27 步已记录到接触，300 步中有 229 步接触计数为正，最高覆盖率却只有 40.38%。推杆碰到了物体，但没有完成对齐。接触次数不足以判断推动是否有效。

## 模型和权重

每步 Transformer 读取两枚递推状态、当前观测和上一动作。决策状态给出 8 条接触边的分布，运动状态与采样的边共同决定二维动作。I-MR2 每两步更新决策状态，每步更新运动状态。更早的观测通过隐状态传递，模型无法直接查询过去每帧。

| 下载检查点 | 主要区别 | 开发集选模 | 测试成功率 | 平均最高奖励 |
|---|---|---:|---:|---:|
| [I-MR2](models/I-MR2.pt?raw=true) | 双速率，内部自由交互 | EMA 100 | **87.88%** | 0.9770 |
| [J-CF](models/J-CF.pt?raw=true) | 定向注意力，反馈上一步离散边 | EMA 100 | 85.38% | 0.9728 |
| [MR2-R](models/MR2-R.pt?raw=true) | 双速率，定向注意力 | Raw 90 | 74.31% | 0.9746 |
| [H-R State8](models/State8.pt?raw=true) | 额外输入推杆速度，供视觉对照 | EMA 90 | 82.44% | 0.9735 |

四份权重均使用 D1、训练种子 42 和物体真值状态。I-MR2 比 MR2-R 高 13.56 个百分点，按场景配对的 95% 区间为 +10.31 至 +16.81。两者选中的权重类型不同，区间也没有涵盖训练种子波动。视觉分支 CNN4 在独立测试中仅成功 2 / 1,600 次。

[逐次评分](results/episodes.csv) · [核心八组配对统计](results/paired_ci.csv) · [训练曲线数据](results/training.csv) · [开发集选模](results/development.csv) · [V5 同场多路径视频](docs/MR2_paths.mp4) · [视觉干预视频](docs/T_intervention.mp4)

## 从校验到复现

在仓库根目录运行。第一步只需 Python 3.11 标准库，校验数据和权重、解压 D2，并从 21,200 条记录重算 15 组成功率。B-R、B0-R 各测 200 次，其他组各测 1,600 次。

```bash
python3 src/verify.py
```

在 Linux 下安装依赖，使用 CPU 对四个模型各运行 8 步，再用保存的动作复放上图三个场景。只加载来源可信且哈希匹配的权重。此检查不重跑完整测试集。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py --smoke
```

以下命令生成一条专家示范。将种子文件替换为 [data/expert_seeds.txt](data/expert_seeds.txt) 可生成全部 1,000 个起点的原始轨迹。每次指定新的输出目录。

```bash
mkdir -p runs
head -1 data/expert_seeds.txt > runs/one.txt
python src/expert_v3.py --seeds runs/one.txt --workers 1 --out runs/example
```

D1 混合 1,000 条专家轨迹和 206 条人类示范，按有效动作帧约 80% / 20% 采样。专家监督取规划边，人类监督取离线推断的目标边。[原始专家回放记录](results/expert_replay.csv) · [数据划分与 GPU 训练、评测命令](docs/HANDOFF.md)

## 使用范围

[MIT 许可](LICENSE)覆盖项目原创代码和四份训练权重。上游环境沿用[原许可](src/LICENSE-PushT)。数据、课程任务书及其他第三方材料不在本项目 MIT 授权内。课程 PDF 原作者为胡丕丕，保留原署名。
