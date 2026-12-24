# 从原始示范重建 D1

训练可直接使用 [D1.npz](../data/D1.npz)。以下步骤只用于重建数据，在仓库根目录运行。建议使用独立的 Python 3.11 环境。生成专家轨迹采用原实验的 Pymunk 6.6.0，训练环境见 [README](../README.md)。

```bash
python3 -m venv .venv-data
source .venv-data/bin/activate
python -m pip install numpy==1.26.4 gym==0.26.2 pymunk==6.6.0 shapely==2.0.7 cffi==1.17.1 zarr==2.18.2 numcodecs==0.12.1
mkdir -p runs
curl -fL --retry 3 https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip -o runs/pusht.zip
python src/expert_v3.py --seeds data/expert_seeds.txt --workers 6 --out runs/expert
python src/build_d1.py --expert runs/expert --human runs/pusht.zip --out runs/rebuilt
```

两个输出目录都须使用新路径。已有原始 V3 轨迹时可跳过 [专家生成](../src/expert_v3.py)，将 `--expert` 指向包含全部 1,000 个按种子命名的 NPZ 文件的目录。[构建脚本](../src/build_d1.py) 校验人类示范压缩包的 SHA-256，检查每条专家轨迹成功且状态连续。若有失败，先查看生成目录中的 `attempts.csv`。

- 专家按[种子顺序](../data/expert_seeds.txt)与[固定划分](../data/expert_splits.json)排列，用规划边监督，保留离边帧。人类示范按种子 42 划分，使用[离线接触与目标边标注](../src/contact_labeling.py)，屏蔽离边帧的选边损失。
- 合并保留全部轨迹。训练、验证、留出各 965、120、121 条。归一化只使用训练集，专家和人类分别占 80% 和 20% 权重。每条轨迹首帧参与动作监督。
- 输出为 `D1.npz` 和 `D1.json`。原版有 186,843 帧。跨平台重新仿真可能产生轨迹差异，Python 版本也可能影响 ZIP 文件头。可用下列命令比较所有数组。

```bash
python - <<'PY'
import numpy as np
with np.load("data/D1.npz") as ref, np.load("runs/rebuilt/D1.npz") as new:
    assert set(ref.files) == set(new.files)
    for key in ref.files:
        np.testing.assert_array_equal(ref[key], new[key], strict=True, err_msg=key)
    print(len(ref.files), "arrays matched")
PY
```
