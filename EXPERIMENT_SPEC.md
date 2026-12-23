# **PushT V6 实验指南（最终收敛版）**

**Multi-Rate Hybrid Streaming Transformer with Cross-Modal Autoregressive Feedback**

以下内容可直接交给 Codex 执行。以此前 V5 实验工程为基础，集中验证少量有明确设计动机的新架构，增加视觉感知能力，并将剩余算力优先用于多种子、数据增强和机制验证。

# **0. 实验目标与执行原则**

V6 包含三项主要任务：

| 研究方向   | 新增内容                    | 核心问题                         |
| ------ | ----------------------- | ---------------------------- |
| 联合生成架构 | 显式跨模态自回归反馈、I-MR2        | 如何改善离散与连续模态的联合生成？            |
| 通用感知   | 轻量 CNN、空间视觉 tokens      | 能否脱离 PushT 特权状态输入，同时保持精度和速度？ |
| 训练与性能  | Policy-Recovery、EMA、多种子 | 新架构是否具有稳定的闭环收益？              |

本轮暂不引入 Event / Continue、复杂门控、动态模态路由、大型视觉基础模型等额外机制。

保持以下基本原则：

- Transformer 作为生成主体。
- 离散与连续模态显式联合生成。
- Continuous action 逐步流式输出，不使用 action chunk。
- 每个物理控制步仅执行一次 Transformer 主计算。
- 保留 V5 所有代码、数据、实验记录与权重。
- 新建独立 `PushT_V6` 工程。
- 不重复训练已有完全对应的模型。
- 充分利用获得授权的 CPU、GPU 和存储资源，自动调度实验。
- 优先增加关键实验的验证深度，而非盲目扩大架构数量。

# **1. 基础架构与 V6 新增设计**

## **1.1 保留 V5 核心设计**

沿用：

- Recurrent Transformer；
- Decision State \\(d_t\\)；
- Motion State \\(m_t\\)；
- 离散接触边分类；
- 离散条件下的连续速度生成；
- 缺失离散标签的 Marginalization Loss；
- K=4 多步自回归监督；
- Multi-Rate 状态更新。

默认模型规模：

| 参数                       | 数值   |
| ------------------------ | ---- |
| Transformer Layers       | 4    |
| Hidden Dimension         | 256  |
| Heads                    | 4    |
| FFN Dimension            | 1024 |
| Edge Embedding Dimension | 32   |
| Velocity MLP Width       | 256  |
| Discrete Classes         | 8    |
| TBPTT                    | 32   |
| Dropout                  | 0    |

本轮不优先进行模型规模搜索。

## **1.2 V6 总体架构**

本轮新增显式离散反馈，并将任务特定观测替换为可插拔感知接口。

## **1.3 新设计 A：I-Multi-Rate**

V5 的 I 架构允许 Transformer 内部自由信息交互，同时禁止连续速度头直接访问 Decision State。

V5 的 J 架构进一步增加严格 Attention Mask。

V6 需要验证将 I 的宽松信息流与 Multi-Rate 状态更新结合是否有效。

定义：

\\[ (\widetilde d_t,\widetilde m_t) = T\_\theta(d\_{t-1},m\_{t-1},Z_t,a\_{t-1}). \\]

状态更新：

\\[ d_t= \begin{cases} \widetilde d_t,&t\bmod R_d=0,\\\ d\_{t-1},&\text{otherwise}, \end{cases} \\]

\\[ m_t=\widetilde m_t. \\]

本轮主要使用 \\(R_d=2\\)，沿用 V5 的 MR2 更新规则。

不再系统搜索 MR4、MR8。

注意：Multi-Rate 仍然是低频状态写回，候选状态每步计算，不是动态计算节省机制。

## **1.4 新设计 B：Cross-Modal Feedback（CF）**

在 V5 中，上一连续动作显式参与后续 Transformer 状态更新，但上一离散模式没有显式反馈。

V6 将 Transformer 输入改为：

\\[ X_t= [d\_{t-1},m\_{t-1}, Z_t,E_a(a\_{t-1}),E_c(c\_{t-1})]. \\]

得到两个候选持续状态：

\\[ (\widetilde d_t,\widetilde m_t) =T\_\theta(X_t). \\]

新的离散模式：

\\[ p_t=\operatorname{softmax}(W_cd_t+b_c), \\]

\\[ c_t\sim\operatorname{Categorical}(p_t). \\]

连续速度：

\\[ v_t= v\_\theta(a\_{t-1},\tau_t,m_t,E_c(c_t)). \\]

连续动作：

\\[ a_t=a\_{t-1}+\frac{v_t}{H}, \qquad H=16. \\]

当前生成的 \\(c_t,a_t\\) 将同时进入下一时刻上下文。

整个过程仍然只需要一次 Transformer 主前向。

### **CF 实现要求**

1. 新增独立的 previous-discrete input token。
2. Episode 第一帧使用 `BOS_C`。
3. 推理时反馈模型自己生成的离散模式。
4. 连续历史反馈使用实际执行、裁剪后的动作。
5. 训练时不能将当前时刻真实 \\(c_t\\) 作为 Transformer 的历史输入。
6. TBPTT 截断不能丢失上一离散模式。
7. 不额外增加当前步第二次 Transformer 前向。

### **训练中的离散历史**

默认使用 CF-TF：

- 上一帧离散标签有效：使用真实上一离散标签；
- 上一帧离散标签无效：使用模型此前预测的离散模式；
- 第一帧：使用 BOS。

采样反馈默认停止离散采样路径的梯度。

如果 CF-TF 表现良好，但部署时出现明显的离散历史分布偏移，再测试 CF-SS10、CF-SS30，将真实历史逐渐替换为模型生成历史。

## **1.5 Mask 定义**

| 架构 | Transformer 内部交互 | 连续速度头 |
| -- | ---------------- | ----- |
| H  | 全交互              | d + m |
| I  | 全交互              | m     |
| J  | 严格 Mask          | m     |

J 的 CF 扩展遵循 V5 原有信息隔离约束：

| Query / Key | d | m | Obs | Prev Action | Prev C |
| ----------- | - | - | --- | ----------- | ------ |
| d           | ✓ | ✓ | ✓   | ✓           | ✓      |
| m           | × | ✓ | ✓   | ✓           | ✓      |
| Obs         | × | × | ✓   | ✓           | ✓      |
| Prev Action | × | × | ✓   | ✓           | ✓      |
| Prev C      | × | × | ✓   | ✓           | ✓      |

注意 PyTorch 布尔 Attention Mask 中禁止与允许位置的实际语义，编写单元测试。

# **2. 核心架构实验**

## **2.1 第一批只新增四组架构**

固定 D1、State-based、100 Epoch、Seed 42。

| ID  | Model    | 信息流 | Rate | CF |
| --- | -------- | --- | ---- | -- |
| A01 | I-MR2    | I   | 2    | ×  |
| A02 | J-CF     | J   | 1    | ✓  |
| A03 | MR2-CF   | J   | 2    | ✓  |
| A04 | I-MR2-CF | I   | 2    | ✓  |

复用 V5 基线：

```plaintext
B0-R
B-R
F-R
H-R
I-R
J-R
S-R
MR2-R
JP-R
```

不对这些模型重复执行已有完全对应的训练实验。

## **2.2 核心消融关系**

| 对照                | 验证内容          |
| ----------------- | ------------- |
| J-R vs J-CF       | 单独增加显式跨模态反馈   |
| MR2-R vs MR2-CF   | CF 对多速率架构的作用  |
| I-R vs I-MR2      | I 架构中的多速率收益   |
| MR2-R vs I-MR2    | 宽松与严格信息流      |
| I-MR2 vs I-MR2-CF | CF 在候选主架构中的作用 |
| S-R vs 最佳双状态架构    | 双状态必要性        |

如果 CF 出现有意义的收益，对最佳 CF 架构补充 `NULL-CF`。

NULL-CF 使用相同的额外 token 数、参数形状和注意力路径，但是 previous-discrete token 始终为一个可学习的常量。

用于排除额外计算容量带来的收益。

## **2.3 仅保留少量附加架构**

| 模型           | 优先级 | 目的                    |
| ------------ | --- | --------------------- |
| MR2-P        | P1  | Phase 与 Multi-Rate 结合 |
| Best-CF-NULL | P1  | CF 参数容量对照             |
| Best-CF-SS10 | P2  | 离散反馈分布偏移              |
| Best-CF-SS30 | P2  | 更强 Scheduled Sampling |

不对所有架构遍历 Phase、反馈、更新频率等变量。

使用开发集选择 V6 主架构候选，最终进入多种子和视觉实验。

# **3. 通用视觉感知模块**

## **3.1 统一观测接口**

```python
class ObservationEncoder(nn.Module):
    def forward(self, observation):
        # [batch_size, num_obs_tokens, hidden_dim]
        ...
```

生成主体只接受 observation tokens。

至少实现：

```plaintext
StateEncoder
LightweightCNNEncoder
ProprioceptionEncoder
```

不要让生成主体依赖具体的六维 PushT 状态定义。

## **3.2 观测定义**

保留三种观测模式：

| 名称     | 输入                | 用途        |
| ------ | ----------------- | --------- |
| State6 | 推杆位置、物块位置、物块角度表示  | V5 架构公平对照 |
| State8 | State6 + 推杆速度     | 增强观测控制组   |
| Vision | RGB + 推杆位置 + 推杆速度 | 通用视觉策略    |

视觉观测：

\\[ o_t^{\mathrm{vision}} = (I_t,p_t,\dot p_t). \\]

推杆速度如果不存在可靠直接测量，使用当前位置与上一时刻位置的后向差分估计。

使用真实控制时间间隔；若没有可信时间间隔，则将其定义为逐步位置变化量，而非物理速度。

第一帧处理初始速度及有效标志，禁止使用未来位置计算当前速度。

### **禁止视觉模型使用以下输入**

- 真实物块精确位置；
- 真实物块旋转角度；
- 专家规划的目标接触边；
- 未来轨迹；
- 未来观测状态。

真实物体状态及接触信息仅作为训练监督或离线分析标签。

在 State/Vision 的严格对照中，应使用具有相同本体信息的 State8 模型，而 V5 的 State6 结果继续作为历史参考。

## **3.3 默认视觉编码器**

输入图像为 128×128 RGB。

| Layer | Channels | Kernel | Stride | 输出尺寸  |
| ----- | -------- | ------ | ------ | ----- |
| Conv1 | 32       | 3×3    | 2      | 64×64 |
| Conv2 | 64       | 3×3    | 2      | 32×32 |
| Conv3 | 96       | 3×3    | 2      | 16×16 |
| Conv4 | 128      | 3×3    | 1      | 16×16 |

每层使用 Padding=1，并采用：

```plaintext
Conv2d → GroupNorm → SiLU
```

最终特征图：

\\[ F_t\in\mathbb R^{128\times16\times16}. \\]

默认空间池化：

\\[ \operatorname{AdaptiveAvgPool}\_{4\times4}(F_t). \\]

生成 16 个视觉 token，每个 token 投影至 256 维，并加入二维空间位置 embedding。

本体观测使用独立 MLP 编码为一个 token。

CNN 特征图

16 视觉 tokens

1 本体 token

17 个观测 tokens → Transformer

优先保留空间信息，不默认使用单个全局池化 token。

## **3.4 视觉编码器实验**

首先固定 H-R 生成主体。

| ID  | Encoder  | Resolution | Visual Tokens | Priority |
| --- | -------- | ---------- | ------------- | -------- |
| V01 | LightCNN | 128        | 4             | P0       |
| V02 | LightCNN | 128        | 16            | P0       |
| V03 | LightCNN | 192        | 16            | P1       |

4-token 版本使用 2×2 Adaptive Pooling。

192×192 版本仅在以下条件之一成立时启动：

- 128 分辨率模型表现出明显空间定位误差；
- 128 模型与对应 State8 基线存在比较大的精度差距；
- 有充足剩余算力，且需要进一步确定性能—延迟上限。

两个 128 分辨率模型都应完成正常训练和评估。

如果轻量 CNN 已经满足要求，不再系统搜索 ResNet、ViT 或其他大型编码器。

## **3.5 视觉感知诊断**

建议在正式训练前完成一次简短的感知能力测试。

使用相同视觉编码器训练或诊断以下预测任务：

- 物块中心位置；
- 物块旋转角度的 sin/cos 表示；
- 推杆与物块的相对位置。

这组实验用于定位视觉编码器是否具备足够的几何表示能力，不作为最终策略的默认训练目标。

尤其不能根据视觉表示预测精度直接推断最终闭环控制成功率。

如果默认端到端视觉策略明显落后，再单独增加 training-only pose auxiliary loss：

\\[ \mathcal L\_{\mathrm{pose}} = \lambda_p\\|\widehat p_b-p_b\\|^2 + \lambda\_\theta\\| \widehat r_b-r_b \\|^2. \\]

其中 \\(r_b=(\cos\theta,\sin\theta)\\)。

真值位姿只用于训练监督，推理时不得输入 Transformer。

默认 V6 Vision 不加该辅助监督。

## **3.6 State/Vision 迁移实验**

选出最佳视觉编码器后，验证：

| 生成架构    | State6 | State8 | Vision    |
| ------- | ------ | ------ | --------- |
| B0-R    | 已有     | 对照     | 新增        |
| H-R     | 已有     | 新增     | 已在编码器筛选完成 |
| MR2-R   | 已有     | 对照     | 新增        |
| Best V6 | 新增     | 新增     | 新增        |

优先完成 H-R 和 Best V6 的严格 State8/Vision 配对。

算力允许时补齐 B0 和 MR2 的 State8 对照，以形成完整的观测类型与生成架构交叉实验。

# **4. 训练目标**

## **4.1 基础连续速度监督**

定义：

\\[ u_t=H(a_t^\*-a\_{t-1}^\*), \qquad H=16. \\]

所有速度计算在统一动作归一化空间完成。

Episode 第一帧：

\\[ a\_{-1}=p_0^{\mathrm{agent}}. \\]

推理时经过一次积分：

\\[ a_t=a\_{t-1}+\frac1H v_t. \\]

保留 V5 的首步监督、动作裁剪和实际动作历史反馈逻辑。

## **4.2 已知离散标签**

对于具有可靠离散标签的样本：

\\[ \mathcal L\_{\mathrm{vel}} = \frac12\\|v\_\theta(a\_{t-1}^\*,h_t,c_t^\*)-u_t\\|^2, \\]

\\[ \mathcal L\_{\mathrm{disc}} = -\log p\_\theta(c_t^\*\mid h_t). \\]

默认离散监督权重：

\\[ \lambda_c=0.2. \\]

离散有效 mask 和连续动作有效 mask 分别处理。

## **4.3 缺失离散标签：边缘化联合生成**

延续 V5 H/I/J/MR 系列的核心训练目标。

对于每种离散模式：

\\[ E\_{t,k} = \frac12\\|v\_\theta(a\_{t-1}^\*,h_t,k)-u_t\\|^2. \\]

边缘化损失：

\\[ \mathcal L\_{\mathrm{mix}} = -\sigma_v^2\log \sum\_{k=1}^K p\_{t,k} \exp\left(-\frac{E\_{t,k}}{\sigma_v^2}\right). \\]

默认：

\\[ \sigma_v=1. \\]

使用 `log_softmax + logsumexp` 实现。

该机制允许连续生成误差反向监督离散模式分布：

\\[ \frac{\partial\mathcal L\_{\mathrm{mix}}} {\partial \ell\_{t,k}} = \sigma_v^2(p\_{t,k}-q\_{t,k}), \\]

其中

\\[ q\_{t,k} = \frac{p\_{t,k}e^{-E\_{t,k}/\sigma_v^2}} {\sum_jp\_{t,j}e^{-E\_{t,j}/\sigma_v^2}}. \\]

默认保留该梯度路径。

这是异构联合训练的重要机制，应予以保留。

## **4.4 多步自回归监督**

默认沿用：

```yaml
ar_window: 4
ar_weight: 0.1
tbptt: 32
```

在连续的合法监督窗口中，使用模型自己的连续历史动作递归预测。

定义：

\\[ \widehat a\_{t+j} = \widehat a\_{t+j-1} + \frac1H v\_\theta( \widehat a\_{t+j-1}, \widehat h\_{t+j}, c\_{t+j}^\* ). \\]

AR Loss：

\\[ \mathcal L\_{\mathrm{AR}} = \frac{H^2}{K-1} \sum\_{j=1}^{K-1} \operatorname{MSE} (\widehat a\_{t+j},a\_{t+j}^\*). \\]

保持 V5 对中间窗口起始状态的实际初始化规则。

CF 模型必须额外传递正确的离散历史，不允许在递归窗口中间重新初始化为 BOS。

默认仍使用真实专家观测，因此这部分监督主要针对动作历史分布偏移，不等同于物理闭环训练。

## **4.5 总损失**

\\[ \boxed{ \mathcal L= \mathcal L\_{\mathrm{grid/mix}} +0.2\mathcal L\_{\mathrm{disc}} +0.1\mathcal L\_{\mathrm{AR}} } \\]

主实验保持与 V5 一致。

- 不默认增加其他辅助损失；
- 不默认增加 K；
- 不改变离散标签定义；
- 暂不加入额外连续时间 Flow Matching Loss。

V5 的 `alpha=0`，因此本轮默认依然是控制网格上的速度参数化学习。不要将其误报为已经验证了完整的连续时间向量场训练。

## **4.6 联合生成机制补充消融**

固定同一个 H 主体，仅改变缺失离散标签的训练处理：

| 模型          | 损失形式         | 连续误差反向监督分类器 |
| ----------- | ------------ | ----------- |
| Soft-Detach | 平均 embedding | ×           |
| Soft-Grad   | 平均 embedding | ✓           |
| Mix-Detach  | 边缘化          | ×           |
| Mix-Grad    | 边缘化          | ✓           |

如果 V5 F-R 与 H-R 的模型定义及训练设置经代码核对完全匹配，则复用 Soft-Detach 和 Mix-Grad 结果。

只新增 Soft-Grad、Mix-Detach 两组。

此实验用于区分边缘化训练的收益来自：

1. 保持多个连续生成分支；
2. 避免平均 embedding；
3. 连续误差反向监督离散分类器。

# **5. 数据构造与数据实验**

## **5.1 重点保留三种数据**

| Dataset | 内容           | 用途         |
| ------- | ------------ | ---------- |
| D1      | 原始专家 + Human | 公平架构消融     |
| D2-N    | 普通专家扩量       | 验证数据规模与多样性 |
| D2-PR   | 模型失败状态的专家纠错  | 改善真实闭环稳定性  |

D2-M、D2-R、D2-MR 可以继续保留，但不安排完整重复实验。

## **5.2 每轮训练样本预算**

维持 V5 的有效动作暴露协议：

| 来源              | D1          | D2-N        | D2-PR       |
| --------------- | ----------- | ----------- | ----------- |
| 原始 Expert       | 128,986     | 64,493      | 64,493      |
| 新增 Nominal      | 0           | 64,493      | 48,370      |
| Policy-Recovery | 0           | 0           | 16,123      |
| Human           | 32,246      | 32,246      | 32,246      |
| **Total**       | **161,232** | **161,232** | **161,232** |

100 Epoch 的目标有效动作暴露量：

\\[ 16,123,200. \\]

V5 Seed 42 的参考优化器更新次数为 19,643。

数据类型消融应匹配有效动作数量和优化器更新预算，同时记录无监督前缀、视觉编码和 AR 分支产生的额外计算量。

## **5.3 视觉数据集构造**

首先构建 `D1-Vision`。

尽可能保留原始轨迹的所有标签及划分：

```plaintext
episode_id
timestep
source
split_id
group_id
rgb
proprioception
action
edge_class
edge_loss_mask
delta_loss_mask
```

图像必须对应执行当前动作之前的环境状态。

构造流程：

1. 检查已有数据是否保存 RGB 观测。
2. 若不存在 RGB，但保存了物理状态，从实际状态恢复环境后渲染。
3. 若仅保存物体位姿与推杆位置，使用相同环境几何及渲染规则重建图像。
4. 必要时执行原始轨迹回放，核对物理状态与动作对齐。
5. 生成 128×128 uint8 RGB 图像。

如果最终需要 192×192 的高分辨率版本，应从原始渲染结果重新生成，不得直接放大 128×128 图像并将其视为新增视觉信息。

允许目标区域出现在图像中，但禁止：

- 接触边标签可视化；
- 专家规划路径可视化；
- 未来运动轨迹可视化；
- 任何其他未来信息泄漏。

图像生成过程应优先 CPU 并行，与 GPU 的 State-based 训练同步进行。

### **工程要求**

- 先构造小规模 Pilot；
- 验收后再批量生成；
- 使用分片存储、压缩或 memory mapping；
- 不将全部数据预先转换为 FP32 存入 GPU；
- 训练时不重复调用环境渲染；
- CNN 在每个 TBPTT block 内批量编码视觉观测；
- 主损失与 AR 分支尽可能共享视觉特征。

若视图重建所需的原始信息缺失，则冻结 State/Vision 均可使用的公共轨迹子集，并在该子集上训练匹配的 State-based 对照。

## **5.4 视觉数据验收**

必须检查：

- Dataset Split 保持不变；
- 图像、动作、离散标签逐帧对齐；
- 初始场景与原始状态一致；
- 视觉输入中无特权标签；
- 原始轨迹数据未被修改；
- 随机抽查至少 30 条轨迹；
- 保存关键帧拼图和轨迹视频；
- 记录新增视觉数据哈希和构建配置。

D1-Vision 验收完成后，使用相同过程构建：

```plaintext
D2-N-Vision
D2-PR-Vision
```

无需一开始就批量渲染全部数据版本。

## **5.5 数据增强实验**

优先运行：

| 模型             | D1 | D2-N | D2-PR |
| -------------- | -- | ---- | ----- |
| H-R            | 已有 | 已有   | 新增    |
| J-R            | 已有 | 已有   | 已有    |
| MR2-R          | 已有 | 新增   | 新增    |
| V6 Best        | 新增 | 新增   | 新增    |
| V6 Best-Vision | 新增 | 新增   | 新增    |

首先复用 V5 已经验收的 Policy-Recovery 数据。

只有在核心实验完成、GPU/CPU 资源充足时，再利用 MR2 或 V6 最佳模型生成新一轮 PR 数据。

新 PR 数据在训练侧场景中构造：

1. 让策略真实执行；
2. 检测长时间无接触、覆盖率回撤、停滞、重复动作；
3. 从实际到达的物理状态调用专家规划器；
4. 保存策略前缀及专家恢复后缀；
5. 策略前缀仅更新上下文；
6. 专家后缀参与动作和离散标签监督。

分别记录数据来源策略、初始场景、触发原因、接管时刻及恢复结果。

# **6. 关键对照实验：联合生成是否必要？**

在主架构出现结果后，增加以下两个重要控制实验。

## **6.1 无语义潜变量模型 U-Latent**

保留与 H 相似的模式分类器、速度分支和网络容量，但取消所有真实接触边 CE 监督。

所有有效连续样本均使用边缘化目标。

用于回答：

**显式接触语义是否具有额外价值，还是任何离散潜变量都能提供相似的多模态生成能力？**

记录：

- 闭环性能；
- 模式使用率；
- 模式熵；
- 有效模式数量；
- 与真实接触边的后验对应关系；
- 潜变量坍塌情况。

## **6.2 随机连续生成对照**

V5 的 B0 为确定性连续策略，而 H/MR2 等属于随机策略，需要避免将随机性本身的收益完全归因于语义异构生成。

可实现一个参数量相近的随机连续头，作为辅助基线。

如果使用 Gaussian Mixture Head，其与无语义离散潜变量模型在数学上可能高度等价。此时不需要将两者人为包装为两项独立创新或重复进行大量实验。

主要保证至少存在一个不依赖真实接触语义的随机生成对照。

# **7. 默认训练协议**

```yaml
model:
  dim: 256
  layers: 4
  heads: 4
  ff: 1024
  dropout: 0
  edge_dim: 32
  classes: 8
  velocity_hidden: 256

architecture:
  mask: I
  decision_rate: 2
  motion_rate: 1
  cross_modal_feedback: true
  feedback_schedule: teacher_forcing
  phase: false

observation:
  type: state6
  visual_encoder: lightweight_cnn
  image_size: 128
  cnn_channels: [32, 64, 96, 128]
  cnn_strides: [2, 2, 2, 1]
  visual_tokens: 16
  proprioception: position_velocity

flow:
  H: 16
  alpha: 0.0

loss:
  strategy: marginalize
  sigma_velocity: 1.0
  edge_weight: 0.2
  ar_weight: 0.1
  ar_window: 4

train:
  batch_size: 32
  epochs: 100
  seed: 42
  optimizer: AdamW
  lr: 0.0003
  weight_decay: 0.0001
  grad_clip: 1.0
  tbptt: 32
  precision: bf16
  ema: false

eval:
  every_epochs: 5
  max_steps: 300
  temperature: 1.0
  decode: categorical
```

该配置以 I-MR2-CF 为示例。其他架构通过参数覆盖实现。

## **7.1 EMA**

在主要实验中可以同时维护 EMA 权重，默认：

```yaml
ema_decay: 0.999
```

保留普通模型权重与 EMA 权重，两者分别进行开发集评估。

EMA 不需要单独启动一次完整训练。

注意不能只报告普通权重或 EMA 权重中测试结果更好的一个；选择规则必须在开发集上确定。

## **7.2 长训练**

默认每组训练 100 Epoch。

以下模型优先扩展至 200 Epoch：

- 最佳 V6 State 模型；
- 最佳 V6 Vision 模型；
- 最佳 D2-PR 模型；
- MR2-R 参考基线。

从完整 100 Epoch checkpoint 继续训练，并保存优化器、随机状态和数据采样顺序。

不默认执行 300 或 500 Epoch。

## **7.3 Checkpoint 选择**

每 5 Epoch 保存开发集结果及 checkpoint。

保留：

```plaintext
best_score.pt
best_success.pt
best_joint.pt
last.pt
```

联合选择规则：

\\[ \mathcal C= \\{k:S_k\ge S\_{\max}-0.01\\}, \\]

\\[ k^\*= \arg\max\_{k\in\mathcal C} \mathrm{Success}\_k. \\]

最高 Score 规则仍然作为 V5 历史比较的基准。

# **8. 实验优先级与算力分配**

## **P0：本轮必须完成**

### **P0-A：四组新架构**

| ID  | Model    | Dataset | Seed |
| --- | -------- | ------- | ---- |
| A01 | I-MR2    | D1      | 42   |
| A02 | J-CF     | D1      | 42   |
| A03 | MR2-CF   | D1      | 42   |
| A04 | I-MR2-CF | D1      | 42   |

### **P0-B：视觉编码器**

| ID  | Model    | Dataset   | Seed |
| --- | -------- | --------- | ---- |
| V01 | H-CNN4   | D1-Vision | 42   |
| V02 | H-CNN16  | D1-Vision | 42   |
| V03 | H-State8 | D1        | 42   |

这七组是首批核心训练任务。

视觉数据 CPU 构造与 State-based 架构实验并行开展。

P0 完成后，根据开发集选出主要生成架构及视觉编码器。

### **P0-C：视觉架构迁移**

训练：

```plaintext
B0-Vision
MR2-Vision
Best-V6-Vision
Best-V6-State8
```

CNN-4 或 CNN-16 采用开发集表现及延迟综合最优配置。

必要时补齐 B0/MR2 对应 State8 控制组。

## **P1：核心结论强化**

### **多种子**

优先补齐以下模型的 Seed 43、44：

| Model              | 原因             |
| ------------------ | -------------- |
| Best-V6-State      | 验证新架构稳定性       |
| Best-V6-Vision     | 验证视觉迁移稳定性      |
| Best-CF 的匹配非 CF 对照 | 确认反馈的真实收益      |
| I-R                | 确认 I-MR2 的独立贡献 |
| S-R                | 验证双状态必要性       |
| H-R D2-N           | V5 高成功率模型复验    |
| J-R D2-PR          | V5 高成功率模型复验    |

V5 已经具有三个训练种子的 J-R、H-R D1、MR2-R 不重复训练。

### **数据扩展**

```plaintext
MR2-R D2-N
MR2-R D2-PR
H-R D2-PR
Best-V6 D2-N
Best-V6 D2-PR
Best-V6-Vision D2-N
Best-V6-Vision D2-PR
```

### **联合生成机制**

```plaintext
Soft-Grad
Mix-Detach
U-Latent
Stochastic Continuous（如与 U-Latent 不重复）
Best-CF-NULL
```

### **其他**

```plaintext
MR2-P
```

Phase 只做上述高价值组合，不进行完整架构 × Phase 搜索。

## **P2：进一步提升最佳模型**

视实际实验结果自动启动：

- 最佳模型 200 Epoch；
- Learning Rate Decay；
- CF-SS10 / CF-SS30；
- 192×192 高分辨率视觉实验；
- Pose Auxiliary Loss；
- 新策略生成的 Policy-Recovery；
- Best-V6 额外 Seed 45、46。

## **P3：剩余算力实验**

核心问题均有充分结果后，才考虑：

- 小规模连续时间 Flow Matching Loss；
- 不同数据混合比例；
- 更大规模恢复数据；
- 少量模型容量消融；
- 不同随机解码温度。

不预先创建大规模笛卡尔积实验。

**P0：架构收敛 + 视觉编码**

4 个新架构、2 个视觉编码器、匹配的状态基线

**多种子**

可靠性

**D2-N / PR**

闭环性能

**机制对照**

因果依据

**P2：最佳模型进一步优化**

200 Epoch、EMA、视觉精度、离散反馈稳定性

# **9. 统一评估协议**

## **9.1 数据划分**

保留原 V5 开发集用于历史结果比较。

新增扩展开发集，以减轻只有 30 个场景造成的 checkpoint 选择波动。

建议：

| 数据集合          | 场景数          | 用途     |
| ------------- | ------------ | ------ |
| V5 Dev        | 30           | 历史可比性  |
| 扩展 Dev        | 100（含原 30 个） | 新模型选择  |
| V5 Test       | 200          | 历史参考   |
| V6 Final Test | 至少 200       | 独立最终确认 |

V6 最终测试场景必须在训练前冻结，并与所有历史及新增训练、开发、测试场景隔离。

V5 Test 已用于本轮设计，不应继续作为唯一独立确认集。

若历史 V5 基线的完整 checkpoint 可用，尽量在相同扩展开发集下重新选模；若只能使用原最佳权重，注明不同选模协议。

## **9.2 闭环评估**

- 每条轨迹最多 300 步。
- 随机策略每个场景采样 8 次。
- 确定性策略每个场景执行 1 次。
- 统一环境初始化协议、动作裁剪和生成随机数规则。
- 主指标采用所有 rollout 的平均结果。
- 禁止使用 Best-of-N 替代单次生成的期望成功率。

默认离散解码：

\\[ c_t\sim\operatorname{Categorical}(p_t) \\]

温度为 1。

Argmax 作为辅助评估。

## **9.3 性能指标**

\\[ \mathrm{Success} = \mathbb1(\max_t C_t>0.95), \\]

\\[ \mathrm{Score} = \mathbb E\left[ \min\left(\frac{\max_t C_t}{0.95},1\right) \right]. \\]

同时报告：

- Success Rate；
- Mean Max Reward；
- Mean Max Coverage；
- Final Reward；
- Success Steps；
- 失败轨迹平均最高覆盖率；
- 严重失败比例；
- 连续动作平滑性；
- 实际接触边命中率。

跨种子报告 Mean ± Sample Std。

采用场景配对 Bootstrap 估计固定权重下的场景不确定性，并单独报告训练种子之间的差异。

## **9.4 机制评估**

只对关键基线和主要新架构进行完整机制分析，不需要每个附加模型都进行数千次重复干预。

重点模型：

```plaintext
S-R
H-R
J-R
MR2-R
I-MR2
MR2-CF
Best-V6
Best-V6-Vision
```

### **状态表征**

- d/m CKA；
- 更新时刻对齐后的 CKA；
- 即时动作增量 Probe；
- 当前和未来 4、8、16、32 步接触边 Probe；
- 下一次稳定接触边 Probe；
- 状态时间自相关。

附加条件 Probe：

```plaintext
Observation only
Observation + d
Observation + m
```

验证持续状态是否提供超越当前观测的信息。

### **跨模态反馈**

对 CF 模型比较：

```plaintext
Normal CF
Zero Previous C
Shuffle Previous C
Constant Previous C
```

另外保留当前离散 embedding 的原有 Zero、Mean、Shuffle 干预。

### **离线递归**

分别测试：

| 模式              | 连续历史 | 离散历史 |
| --------------- | ---- | ---- |
| Teacher Forcing | 真实   | 真实   |
| Action AR       | 生成   | 真实   |
| Discrete AR     | 真实   | 生成   |
| Joint AR        | 生成   | 生成   |

测量第 1、2、4、8、16、32、64 步递归误差。

### **物理干预**

- 决策状态 Reset / Swap；
- 运动状态 Reset / Swap；
- 强制离散接触模式；
- 上一动作扰动；
- 物理动作扰动。

多速率模型的状态干预需要记录其发生在状态更新前、更新后或非更新帧，避免干预立即被覆盖。

# **10. 感知精度与高速推理评估**

本轮视觉实验最重要的问题有两个：

1. 是否在闭环任务中造成明显精度损失？
2. 是否破坏低延迟流式生成优势？

必须分解推理耗时：

\\[ T\_{\mathrm{policy}} = T\_{\mathrm{preprocess}} +T\_{\mathrm{encoder}} +T\_{\mathrm{transformer}} +T\_{\mathrm{heads}} +T\_{\mathrm{postprocess}}. \\]

| 指标                   | State6 | State8 | Vision |
| -------------------- | ------ | ------ | ------ |
| Success              | ✓      | ✓      | ✓      |
| Score                | ✓      | ✓      | ✓      |
| Encoder Latency      | ✓      | ✓      | ✓      |
| Transformer Latency  | ✓      | ✓      | ✓      |
| Complete P50/P95/P99 | ✓      | ✓      | ✓      |
| Parameter Count      | ✓      | ✓      | ✓      |
| GPU Memory           | ✓      | ✓      | ✓      |
| Training Throughput  | ✓      | ✓      | ✓      |

Benchmark 条件：

- 相同 GPU 和推理精度；
- Batch Size=1；
- 至少 100 次 warmup；
- 至少 1,000 次正式测量；
- 正确 CUDA synchronization；
- 尽量使用无其他训练任务干扰的 GPU；
- 分别记录 GPU-resident latency 和完整策略计算延迟；
- 模拟器渲染、图像传输、环境物理计算分别记录。

目标：

| 指标               | V6 初步目标           |
| ---------------- | ----------------- |
| State-based 性能   | 追平或超过 V5 最佳架构     |
| Vision-based 性能  | 尽可能接近匹配 State8 基线 |
| State-based 延迟   | 基本保持 1–2 ms 水平    |
| Vision-based P95 | 争取 5 ms 以内        |
| Action Chunk     | 不使用               |

这些都是研究目标，未达到时需要报告真实结果及瓶颈。

若视觉模型失败较多，优先检查：

- 位置与方向估计精度；
- 接触附近空间分辨率；
- 视觉 token 是否不足；
- 图像与物理控制时间对齐；
- 感知编码器训练是否充分。

不直接通过增大整个 Transformer 来解决感知问题。

# **11. 自动调度与算力利用**

## **11.1 资源检查**

读取实际机器的 GPU、CPU、显存及磁盘状态。

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
free -h
df -h
```

V5 曾使用 GPU 6、7，但不得默认它们在本轮仍然空闲。

仅使用获授权的设备。

## **11.2 并行数测试**

状态模型优先测试：

```plaintext
1 / 2 / 3 / 4 / 5 processes per GPU
```

视觉模型根据显存分别测试：

```plaintext
1 / 2 / 3 / 4 processes per GPU
```

测量真实训练吞吐、显存峰值、CPU 负载、数据等待及各进程 step time。

选择整卡或整个计算节点总吞吐最高、同时具有合理稳定性的并行配置。

不能只根据显存占用或 GPU 利用率判断最佳并发数。

视觉数据加载可能与 CPU 渲染争用资源，应监控 I/O 和数据准备时间。

## **11.3 自动实验队列**

执行顺序：

1. 数据及代码验收；
2. P0-A 核心架构训练；
3. 同时在 CPU 构造 D1-Vision；
4. 视觉数据通过验收后启动 P0-B；
5. 根据开发集选择主架构和视觉编码器；
6. 运行视觉迁移实验；
7. 补齐多种子与 D2-N / D2-PR；
8. 完成机制消融；
9. 若资源仍可用，执行 200 Epoch、辅助视觉实验及进一步数据增强。

应保持队列充足，使已授权 GPU 在没有故障的情况下尽量持续运行。

若视觉数据尚未完成，优先运行其他合法的 State-based 实验，不必等待。

若 CF 没有显示出实际收益，仍保留完整负面结果，并减少不必要的 CF 组合扩展。

若轻量 CNN 已经达到性能和延迟要求，则不启动大型视觉编码器搜索，将资源转给多种子及恢复数据实验。

## **11.4 容错与续训**

每个任务记录：

```plaintext
pending
running
completed
failed
retrying
blocked
```

支持：

- Checkpoint 断点续训；
- NaN 检测；
- OOM 检测；
- 日志停滞检测；
- 数据异常检查；
- 磁盘空间监控；
- 失败任务隔离及合理重试。

如果 OOM 后降低 microbatch，应采用梯度累积尽量保持原有效 batch size，并明确记录配置变化。

不得静默修改模型结构、训练目标或数据来获得更好的实验结果。

# **12. 工程目录与产出**

建议：

```plaintext
PushT_V6/
├── README.md
├── EXPERIMENT_SPEC.md
├── configs/
├── models/
│   ├── transformer.py
│   ├── observation_encoder.py
│   ├── discrete_head.py
│   └── velocity_head.py
├── data/
│   ├── manifests/
│   ├── vision/
│   └── audits/
├── training/
├── evaluation/
├── scripts/
├── tests/
├── runs/
├── logs/
├── results/
└── reports/
```

每组实验至少保存：

```plaintext
config.yaml
command.txt
metadata.json
training.csv
development.csv
test.csv
offline.csv
mechanisms.csv
probes.csv
latency.csv
checkpoints/
rollout_videos/
```

记录真实模型参数量、训练 seed、数据哈希、Git commit、GPU、optimizer steps、有效动作数和训练时间。

最终输出：

- `V6_report.html`：完整交互式实验报告；
- `V6_summary.md`：核心结论与证据；
- `architecture_ablation.csv`；
- `vision_comparison.csv`；
- `seed_comparison.csv`；
- `latency_comparison.csv`；
- `mechanism_analysis.csv`；
- 最佳 State-based 和 Vision-based 模型权重；
- 成功与失败轨迹视频。

# **13. 最终报告应重点回答的问题**

报告围绕以下四个核心问题组织，不需要逐项展示所有低价值超参数搜索。

| 研究问题                   | 主要证据                                |
| ---------------------- | ----------------------------------- |
| Multi-Rate 与宽松信息流是否互补？ | I-R、MR2-R、I-MR2                     |
| 显式跨模态反馈是否具有价值？         | J-CF、MR2-CF、I-MR2-CF、NULL-CF        |
| 异构联合生成是否具有独立收益？        | 边缘化机制消融、无语义潜变量、随机连续对照               |
| 架构是否具有通用性和高速生成能力？      | State/Vision 配对实验、视觉 token 消融、端到端延迟 |

最终推荐三个模型：

1. 最佳 State-based 模型；
2. 最佳 Vision-based 模型；
3. 最具研究价值的联合生成架构。

不能因为某个模型成功率最高，就直接认定其架构最具有创新价值。

# **14. 开始执行**

请按照以下顺序启动任务：

1. 审查 V5 实际代码、数据和已有模型定义。
2. 创建独立 V6 工程。
3. 实现 I-MR2 与 Cross-Modal Feedback。
4. 完成 Mask、历史反馈、损失及 TBPTT 单元测试。
5. 启动四组核心 State-based 架构训练。
6. 并行构建、验收 D1-Vision。
7. 训练 CNN-4、CNN-16 与 H-State8。
8. 根据开发集结果动态启动视觉迁移、多种子与数据增强。
9. 完成关键机制分析及最终独立测试。
10. 自动更新实验报告，并在有剩余算力时继续执行下一项有价值的高优先级实验。

**不要等待人工逐项确认，不要无故停止实验。将有限的架构搜索与充分的实验验证结合起来。**

这版相较于上一版指南，我主要做了以下调整：

- 将核心新增架构收敛为 **4 组**；
- 将默认视觉配置扩大到 **16 个空间视觉 tokens**；
- 增加推杆速度，并设置匹配的 State8 控制组；
- 首批视觉编码器仅测试 4-token 和 16-token；
- 不再进行大量更新频率、Phase 和视觉骨干网络排列组合；
- 剩余算力优先投入多种子、Policy-Recovery、机制验证及长训练。

视觉配置目前是基于 PushT 场景复杂度作出的工程判断，尚未实际验证。最终应当根据感知精度、闭环成功率和完整策略推理延迟共同确定。