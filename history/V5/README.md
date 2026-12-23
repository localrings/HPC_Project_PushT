# PushT V5 Overnight

入口为 results/report.html。精简包包含代码、配置、数据版本、日志、逐场景结果与视频。完整包还包含权重、专家数据、前缀、D1/D2 数组与轨迹，SHA256SUMS 可逐文件校验。队列状态位于 status.json。运行中的快照不是最终结果。

## 协议与复现

使用服务器 PushT_V5_Overnight 和 ../.gpu/bin/python。复现请复制到独立新目录，保留 data、dataset、frozen、hybrid_pusht、src、seeds、configs 和 dataset_audit。切勿在正在训练的实验目录重复启动。V4 只读源位于 ../PushT_V4_Mixed_100。完整包中 v4_best 为所用 V4 权重副本。

- 物理检查与场景冻结由 python audit.py 执行。相同姿态恢复使用角度优先和质心位移补偿。物理状态记录的顺序为推杆 xy、物块 xy、角度、推杆 vx vy、物块 vx vy、物块角速度、接触数、覆盖率。
- 每个模型的 V4 复评命令为 CUDA_VISIBLE_DEVICES=7 python v4test.py J，其他模型替换最后的名称。旧版生成首步仍保留原逻辑。p0/*_repro.csv 对照两种构建上下文和随机种子，原始开发集比对文件需保留 V4 checkpoint 文件夹。
- CPU 数据使用 python generate.py N、M、R、PR，每次传一个类型。pilot 作为第二参数先执行小样本。PR 先运行 CUDA_VISIBLE_DEVICES=6 python prefix.py。触发规则按覆盖率回撤、连续无接触、平台期、重复动作顺序判定，详见 prefix.py。每次候选的成功、失败、拒绝及原因见 pool/*/audit.jsonl，未触发的策略前缀记录见 pool/prefix/block*。
- 数据版本用 python data.py D1 和 bash build.sh 生成。以首次生成的 NPZ 哈希为准。V4 归一化统计沿用到全部版本。D2 实际训练每轮从原始和新增各取 64,493 个专家动作，按两个轮次互补抽取，边界按整轨迹前缀截断。PR 无监督区间只更新上下文。为严格匹配 D1 优化器步数，D2 在需要时累积相邻 TBPTT 块梯度，记录计算帧和块数。D1 计划步数由 schedulecheck.py 验证，D2 开始时以 J-R 实际 100 轮记录为准。
- 正式命令见各 runs/*/command.txt。例 CUDA_VISIBLE_DEVICES=6 python -u train5.py J-R D1 42 100。相同目录已有 last.pt 会恢复。每五轮存 ep*.pt、dev*.csv，best.pt 按主生成协议平均最高奖励选择，success.pt 按最高成功率选择。最后的 last.pt 含优化器和随机状态。
- 测试与机制评估示例 CUDA_VISIBLE_DEVICES=6 python assess.py J-R_D1_42。场景和生成重复编号通过 SeedSequence [50731, scene, rep] 绑定，Gumbel 最大值等价于温度 1 的逐步分类采样。多步分支使用真实观测、真值模式和递归生成动作。评估离线窗口固定 64 步、步幅 16。独立测试不参与选模。统计结果由 python report5.py 更新。
- 依赖环境见 environment.txt。主队列使用 python dispatch.py，监控和打包使用 python watch.py，定期更新报告并执行 python package.py 与 python package.py --full。后台调度记录见 logs。未完成的 P3 可选项目不作已完成结果使用。


2U 沿用同组同种子 100 轮断点，保留历史权重及指标，第 101–200 轮重复相同样本预算日程以严格得到 2U。额外扩量重复种子在 extras.py 中用开发集比较触发。
