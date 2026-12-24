# 从接触决策到运动

[返回项目](../README.md) · [数据](../data/D1.json) · [训练](../src/train.py) · [推理](../src/roll.py)

公开名称与训练参数见 [README 对照表](../README.md#reproduction)。命令、文件名和历史记录沿用原始编号。

## 一步如何生成

State6 观测由推杆位置、物块位置、物块角度的余弦与正弦组成。每个控制步，四层、四头、宽度 256 的 Transformer 读取当前观测、上一动作及单个递推状态。首步用推杆位置作为积分起点。接触头给出八条边的分类分布，速度头读取更新后的状态、动作起点与采样的边嵌入。以下公式在标准化动作坐标下省略了最后的解标准化和边界裁剪。

$$
h_t=T_\theta(h_{t-1},o_t,a_{t-1}),\quad
c_t\sim\pi_\theta(\cdot\mid h_t),\quad
a_t=a_{t-1}+f_\theta(h_t,a_{t-1},c_t)/16.
$$

固定上下文和边后，速度是确定的。不同轨迹可以来自离散采样。这里用物理动作序列的差分监督速度，1/16 为模型积分系数，模拟器控制频率为 10 Hz。HSP 没有从噪声到数据的完整 Flow Matching 采样过程。每步只执行一个动作，下一状态由模拟器返回。

## 为什么接触模式可能有用

令 H 表示含动作起点的上下文，C 为真实接触模式，V 为专家速度。平方误差下最优预测分别是条件均值 f 和 g。

$$
f(H)=\mathbb E[V\mid H],\qquad g(H,C)=\mathbb E[V\mid H,C].
$$

将 V − f 拆成 V − g 和 g − f。给定 H、C，第一项的条件均值为零，故交叉项的期望为零。

$$
\mathbb E\|V-f\|^2-\mathbb E\|V-g\|^2
=\mathbb E\|g-f\|^2\ge 0.
$$

两条可行接触路径可能要求向相反方向移动。知道正确模式能减少平均不同方向带来的误差。上述保证仅适用于真实模式和最优回归器。采样出的错误接触边可能降低闭环成功率。

## 部分标注与训练损失

见 [loss.py](../src/loss.py) 的 grid_joint 和 objective。对二维速度，令每个模式的误差为两维平方误差的平均值。标签可靠时用指定边的误差和分类交叉熵。缺失标签时使用

$$
L_{miss}=-s^2\log\sum_{c=1}^8\pi_c\exp(-e_c/s^2),\quad
e_c=\tfrac12\|v^*-f_c\|^2,\quad s=1.
$$

实际代码在对数域用 log-sum-exp，混合的是各模式的指数权重。动作与分类分别按各自有效帧数归一化，分类权重 0.2，另加权重 0.1 的四步自回归损失。数据中的计划边可以先于实际接触，角点与缺标帧不能简单算为误判。

## 数据和协议

- D1 由 1,000 条自动专家轨迹和 206 条清洗后的人类轨迹组成，训练 / 验证 / 留出分别为 965 / 120 / 121 条。仿真闭环比较场景独立编号。可查看[专家生成器](../src/expert_v3.py)、[种子](../data/expert_seeds.txt)和[回放核验](../results/expert_replay.csv)。从原始示范到 D1 的完整流程见[数据集生成](DATASET.md)。
- 每轮 161,232 个有效动作，专家 128,986、人类 32,246。AdamW 学习率 0.0003，EMA 0.999，截断反向传播长度 32。训练 100 轮，每 5 轮保存原始和 EMA 权重。状态每 5 轮、视觉每 20 轮做开发评估。
- 开发集 100 场景。在距最佳平均最高奖励 0.01 以内的候选中，依次按成功率、奖励、较早轮次选择。架构按三种子开发成功率均值选择。各组最终选中的轮次与权重类型见[独立比较表](../results/independent_test.csv)。文件名中的 v7 用于区分同名旧权重。
- 独立比较场景 710000–710199，每条最多 300 步。最高覆盖率严格超过 0.95 为成功，低于 0.8 为严重失败。最高奖励为最高覆盖率除以 0.95，上限 1。均值按所有采样计算，种子间波动用样本标准差。配对区间以场景为单位重采样 5,000 次。
- [延迟表](../results/latency.csv)的 control 包括输入处理、模型、采样和动作回传，视觉含渲染。loop 另含物理步进。预热 100 步，实测 1,000 步，单位毫秒，peak_MB 为框架分配峰值。

## 复现命令

从根目录按 [README](../README.md) 安装依赖。训练与完整评估需要 Linux 和 CUDA。用不同 seed 生成各自的 runs 子目录。仅加载来源可信且校验通过的权重。

```bash
export CUDA_VISIBLE_DEVICES=0  # 按本机分配的设备调整
python src/verify.py --smoke
python src/train.py --model S-R --seed 42
python src/evaluate.py S-R_D1_42 test
```

状态消融将 S-R 替换为 S-B0、S-B 或 S-Discrete，评估时同步修改目录名。视觉训练先生成缓存，再用 [PyTorch ResNet-18 权重](https://download.pytorch.org/models/resnet18-f37072fd.pth) 初始化，保存到 `weights/resnet18-f37072fd.pth`。

```bash
python src/vision_data.py 128 D1
python src/train.py --model S-R --obs R2 --seed 42
python src/evaluate.py S-R_D1_42_R2 test
# 先完成同种子的状态 HSP 训练，生成 runs/S-R_D1_42/best_joint.pt
python src/train.py --model PolicyKD --obs R2 --seed 42
python src/evaluate.py PolicyKD_D1_42_R2 test
```

### 对照如何实现

- [Continuous 与 Continuous + Edge Supervision](../src/ablation.py)共用直接回归头，分类权重分别为 0 和 0.2。HSP 让动作头读取接触条件，同时处理缺标样本。
- [Fully Discrete](../src/discrete.py)将两个坐标轴的单步位移分别量化为 513 类，范围 ±32 像素，间隔 0.125 像素。接触边仍采样，各轴按最大概率解码，反馈离散化后的动作。分类目标与解码方法也随表示改变。
- [Visual HSP + Distillation](../src/distill.py)保留视觉策略损失，额外加入 0.2 倍教师到学生的边分布 KL 和 0.25 倍条件速度均方差。有标签时按真实边对齐，缺标时用教师概率加权。教师冻结，学生的 ResNet-18 至 Layer 3 参与训练，使用固定的批归一化统计。推理无需教师。公开权重只包含状态 HSP。
- 上述命令每次训练一个种子。将 42 分别改为 43、44，并复用各自训练好的教师。运行目录中的 final 指原有独立比较场景，未使用新的确认集。

### 如何读结果

[配对区间](../results/paired_ci.csv)先平均同一场景内的重复和种子，再按场景重采样。steps_common_success 仅含双方共同成功的匹配轨迹，要求每个种子均有匹配，共 197 个场景。表中比例差乘 100 得到百分点。

[物理干预](../results/intervention.csv)使用种子 42 的状态 HSP，开发集 100 场景、800 个回合中有 789 个触发，按场景等权。按静止物块、直线到边中点及 120 像素预算近似可达性。干预 12 步后释放，32 步内连续 3 步唯一接触指定边算命中。near、alternative 和 far 分别表示最近可达、次近可达和超预算边。

[整链判定](../results/chain.csv)只使用比较集每场景第一个重复。连续至少 3 步唯一接触同一边形成稳定事件。回看事件前连续无接触的至多 8 步，计划边多数须匹配实际边。至少有一个可评事件、所有可评事件通过且任务成功才计入 joint。接触段越多，整链出错机会越多。终止由模拟器判定。干预和整链表提供汇总，逐次评分文件不含逐帧接触信息。

### 外部对照 SFP2

公开名称为 Streaming Flow Policy (adapted)。

参考 [Streaming Flow Policy](https://arxiv.org/abs/2505.21851)。使用[固定版本网络](https://github.com/siddancha/streaming-flow-policy/blob/ea08aa9bf24fe9960abc85d5ed69023ce7a91cc8/streaming_flow_policy/pusht/dp_state_notebook/network.py)和[本项目适配器](../src/sfp2.py)。时间编码放大 100 倍，初始噪声 0.4，稳定化增益 10，训练集 Min-Max 归一化，14 个积分区间，两帧观测固定 8 步。保留 D1、State6、统一优化预算和先积分再执行约定。此结果仅代表本项目的动作模仿适配。

```bash
curl -fL https://raw.githubusercontent.com/siddancha/streaming-flow-policy/ea08aa9bf24fe9960abc85d5ed69023ce7a91cc8/streaming_flow_policy/pusht/dp_state_notebook/network.py -o src/sfp_upstream.py
python src/sfp2.py train --seed 42
python src/sfp2.py test --seed 42
```

环境代码见[上游许可](../src/LICENSE-PushT)，原有[项目许可](../LICENSE)的四份权重指历史提交中的文件。新发布的 HSP 权重未另行指定许可，数据与任务书不在 MIT 授权范围内。

## Demo guide

All four videos replay seed 42, draw 0. They show selected cases. The closing statistics use the broader evaluation sets described in the README. Blue edges are executed decisions, orange edges are overrides, and green arrows show three times the change in commanded target. The initial target is the initial pusher position. Coverage and block geometry are shown after execution. A completed side holds its last frame.

| Clip | Scene | What to look for |
|---|---:|---|
| Joint generation | 710029 | The edge and the two commanded increments update at every step. |
| Contact intervention | 610057 | Same development prefix and weights. The right side forces E4 on steps 14–25. Playback slows to 0.25× around the intervention. Both paired clips use 100 Hz physics replay of the saved 10 Hz targets. |
| Fine control | 710103 | Both cross 90% (steps 82 and 99). HSP finishes on step 101 at 95.34%. Fully Discrete peaks at 94.35% and ends at 90.45% after 300 steps. Playback zooms to 0.5× speed near the threshold, then runs at 2× after HSP finishes. |
| Vision | 710098 | The pre-action 128 × 128 image on the left was reconstructed with the evaluation renderer. The right shows the resulting motion. The student also receives pusher proprioception. |

Download [lab.html](demo/lab.html?raw=true) and open it in a browser. Use Space to play or pause and the arrow keys to step. In the third tab, both policies succeed on scene 710051. Select scene 710029 for a case where the fully discrete policy finishes sooner. The fourth tab compares students with and without distillation. The player uses saved targets and physically replayed poses. It does not run policy inference.
