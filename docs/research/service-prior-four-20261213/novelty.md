# 四方向架构查新记录

日期：2026-12-13。查新用于决定是否满足仓库约定的“先创新性、后指标”立项门槛，不用于声称首次发现。检索覆盖 arXiv、OpenReview、公开论文索引和作者公开页面；关键词按“架构/机制”“微服务或 AIOps”“异常检测或服务遥测”三组交叉组合，并回查候选工作的引用与方法章节。子代理分别复核 A/B 与 C/D。

## 结论摘要

| 方向 | 当前结论 | 可执行差异 | 立项状态 |
| --- | --- | --- | --- |
| A-CS | 所查范围未见同构 | 在同一个服务先验 GRU 后，由数值预测修正头和可用性预测修正头双向交换表征；A-split 保留同容量分支 | 可试，不能称首次 |
| B-RKF | 所查范围未见同构 | GRU 原路径不变，另对四窗数值历史做鲁棒随机游走滤波，并把旁路状态修正加到下一窗预测；B-KF 隔离一般滤波收益 | 可试，不能称首次 |
| C-CA | 所查范围未见同构 | A0 继续看完整输入，但独立跨模态修正专家在训练和推理均删除目标模态的值、mask 和可用位；C-all 允许目标历史 | 可试，不能称首次 |
| D-DLN | 所查范围未见同构 | 资源预测旁路使用执行计数与资源的局部双线性格点，仅沿计数轴保序；D-free 取消保序投影 | 可试，不能称首次 |

## A：任务间表征交换

检索词：`cross-stitch`, `soft task sharing`, `joint observation mask forecasting`, `cross-stitch GRU`, `microservice AIOps anomaly detection`。Misra 等的 Cross-Stitch Networks 建立了软任务共享机制；循环网络也有相关接法。Eadro 将异常检测与根因定位联合建模，GRU-D 使用观测掩码和时间间隔参与递归。所查工作没有发现“服务先验 GRU 的数值与遥测可用性两个预测修正头之间，按通道双向交换表征”的同构连接。

边界：任务不同、两个 head 或多任务损失本身不构成新颖性。A 的可检验差异是交换矩阵发生在两次非线性之间，且 A-split 具有相同分支容量。若 A-split 已提升，不能把收益归于交换。

参考：Misra et al., *Cross-Stitch Networks for Multi-task Learning*, CVPR 2016；Eadro 的微服务异常检测与根因定位工作；GRU-D 的缺测感知递归建模。

## B：鲁棒历史状态旁路

检索词：`robust Kalman innovation clipping`, `recurrent state contamination`, `GRU Kalman microservice anomaly`, `Hi-RCA filtering anomaly service`。已有工作研究 Kalman 创新量限幅、用滤波估计误差定位异常服务，以及把循环网络放入滤波器内学习增益。所查范围没有发现“保留 GRU 全历史预测路径，同时按字段用固定鲁棒滤波历史状态生成预测旁路”的同构架构。

边界：B 只过滤历史旁路，不改变 GRU 内部状态，也不平滑当前评分目标。B-KF 与 B-RKF 共享旁路容量和滤波公式，仅移除创新限幅；若两者都有效，只能支持一般历史平滑，不能归因于鲁棒机制。

参考：Fang et al., *Robust Kalman Filtering* 相关工作；Hi-RCA 的服务异常定位与滤波误差估计；KalmanNet 的可学习滤波增益。

## C：目标模态历史隔离

检索词：`cross-modal prediction`, `masked modality`, `leave-one-modality-out attention`, `microservice anomaly cross attention`, `ARMOR`, `AnoFusion`, `ART`。ARMOR 采用随机模态遮蔽的缺失感知融合；AnoFusion 先做图融合再用 GRU 预测；ART 串联 Transformer、GRU 与 GraphSAGE；近期自回归方法使用交错模态和因果掩码，但仍可看到更早的同模态历史。所查范围没有发现“全输入 GRU 与目标历史始终不可见的独立跨模态修正专家并行保留”的同构连接。

边界：C 的隔离只约束修正专家，不能被表述为因果识别。C-all 是必要对照；目标扰动不改变 C-CA 专家输出，只能证明接线隔离，不证明异常因果关系。

参考：AnoFusion, arXiv:2305.18985；ARMOR, arXiv:2603.25538；ART 及相关微服务跨模态预测工作。

## D：单调局部格点旁路

检索词：`monotonic lattice`, `shape-constrained forecasting`, `workload-resource GRU`, `deep lattice network microservice anomaly`, `load-aware microservice anomaly detection`。Deep Lattice Networks 已提出部分单调格点；负载感知微服务异常检测使用负载区分性能干扰。所查范围没有发现“服务先验 GRU 后接仅沿执行计数轴受约束的资源格点旁路，并以修正项形式参与异常分数”的同构组合。

边界：单调性是领域假设，不是架构名称本身。D 只约束旁路的计数轴，整个 GRU 仍可非单调；D-free 用相同格点和参数取消投影。若资源与执行计数关系在 Normal fit 中不稳定，必须保留负证据。

参考：You et al., *Deep Lattice Networks and Partial Monotonic Functions*, NeurIPS 2017；负载感知微服务异常检测相关 ICPE 2024 工作。

## 复核限制

- 检索结果没有覆盖付费数据库和所有未公开代码；“未见同构”不是首次性证明。
- 查新只判断是否允许进入探索性实验，最终论文需在冻结实现和结果基础上再次更新检索日期、版本、作者代码和引用网络。
- 任一方向若在正式复核中发现同构，应从高优先级创新候选降为机制对照，不能靠调参或改成功判据保留主线地位。
