# HPC_Project_PushT

26Fall HPC final project · 用一个流式 Transformer 同时预测接触边和推杆动作。

**[实验交接](docs/HANDOFF.md)**　·　[独立测试](results/independent_test.csv)　·　[视觉对照](results/vision_dev20.csv)

## 两个可以直接运行的模型

| 权重 | 用途 | 独立测试成功率 |
|---|---|---:|
| [I-MR2](models/I-MR2.pt) | 主模型。决策状态每两步更新，运动状态每步更新 | **87.88%** |
| [State8](models/State8.pt) | H-R 主体的低维状态参照，供视觉实验对比 | 82.44% |

两个模型均使用物体真值状态。表中结果来自 D1、训练种子 42、200 个独立场景各 8 次采样。视觉分支仅保留同条件对照，尚未确定最终视觉模型。

## 快速开始

在仓库根目录运行。第一条命令仅需 Python 3.11 标准库，检查数据和权重、解压 D2，并从 1,600 条配对记录复核八组成功率。

```bash
python3 src/verify.py
```

在 Linux 环境安装依赖后，可用 CPU 执行两组短闭环回放。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py --smoke
```

## 仓库导航

| 目录 | 内容 |
|---|---|
| [docs](docs/) | 交接文档、同场多路径与视觉干预视频 |
| [src](src/) | 训练、推理、评估、环境和实验配置 |
| [data](data/) | D1、D2-N、D2-PR 数据与校验信息 |
| [models](models/) | 通过开发集选模的两份权重 |
| [results](results/) | 独立测试、配对统计与视觉诊断 |

实验设计、训练命令、评估规则和后续取舍见[交接文档](docs/HANDOFF.md)。生成的训练日志、断点和图像缓存不进入版本库。
