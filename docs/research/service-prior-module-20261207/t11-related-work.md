# T11 文献核对：GAF / GPG 的最接近相关工作

日期：2026-12-08
范围：只回答「与 GAF（可用性条件 FiLM 数值头）和 GPG（邻居可用性门控校正可用性 logit）最接近的 3–5 篇是什么，差异在哪」。
方法：WebSearch / WebFetch 读取 arXiv 摘要页、arXiv HTML 版、Crossref 元数据；检索词只用公开方法名与概念名。
局限：多数条目只读到摘要页或 HTML 摘要段，ARMOR 读到了 HTML 版方法段的大部分（约前 10 万字符），其余未读全文。ADmM 的 ACM 页面返回 403，只拿到搜索结果摘要。「核实状态」一栏如实标注。

本文件不是系统性综述。「没找到更接近的工作」只代表本次有限检索未找到，不代表不存在。

## 1. FiLM：Visual Reasoning with a General Conditioning Layer

- 作者/年份/venue：Ethan Perez, Florian Strub, Harm de Vries, Vincent Dumoulin, Aaron Courville；AAAI 2018（Proceedings of the AAAI Conference on Artificial Intelligence, 2018）。
- 链接：https://arxiv.org/abs/1709.07871 ；AAAI 页面 https://ojs.aaai.org/index.php/AAAI/article/view/11671
- 核实状态：arXiv 摘要页已读，题名、作者、AAAI 2018 已确认；Crossref（doi 10.1609/aaai.v32i1.11671）确认题名、作者、年份、容器名。AAAI 官网页面被反爬拦截，未能直接打开，该链接只由 Crossref 的 DOI 间接支持。
- 内容与差异：FiLM 用外部条件（原文为问题文本）生成逐特征的缩放与平移（γ、β），调制网络内部特征。GAF 直接沿用 h' = h⊙(1+γ)+β 这一形式，只是条件换成「服务先验概率 + 最近有效窗的模态可用性 + 有效窗数」，作用对象是 GRU 隐状态，且只给数值预测头；与原文的差异在任务、条件来源和零初始化（原文是否零初始化未核实）。
- 对定位的含义：FiLM 本身是现成结构，GAF 不构成结构层面的新机制，最多是「把它用在预测式先验 GRU 的数值头上」。检索中还看到 Temporal FiLM（NeurIPS 2019）、Hyper RNN（arXiv 2408.04829，音频）等把 FiLM 接到序列/循环模型的工作，这两篇只读了搜索摘要，未核实，因此不单列。本次检索没有找到「FiLM + 神经预测器 + 异常检测」的现成组合，但该检索很浅。

## 2. GRU-D：Recurrent Neural Networks for Multivariate Time Series with Missing Values

- 作者/年份/venue：Zhengping Che, Sanjay Purushotham, Kyunghyun Cho, David Sontag, Yan Liu；Scientific Reports 8(1), 6085, 2018；arXiv 预印本 2016。
- 链接：https://arxiv.org/abs/1606.01865 ；期刊 DOI https://doi.org/10.1038/s41598-018-24271-9
- 核实状态：arXiv 摘要页已读；Crossref 确认期刊名、卷、期、文章号、年份、作者。Nature 官网页面做了一次重定向未跟进，未直接打开。
- 内容与差异：把「缺失模式本身含有信息（informative missingness）」写进 GRU，输入端用掩码和距上次观测的时间间隔，并用衰减机制替代插补；任务是有监督预测（分类）。本工作的可用性是被预测的目标之一（BCE 头）加服务先验，同时在输入里已有掩码和可用性位（28 维输入的 [12:28]），GAF 又把「最近有效窗可用性」和先验概率作为条件调制数值头；这是预测式、Normal-only 的设定，没有标签。
- 对定位的含义：「缺失/可用性模式作为模型信息」本身是已有思想，GAF 的条件信息在 GRU 输入里已经存在（spec §11 已指出），因此增益可能只来自多了乘法交互。补充：Lipton, Kale, Wetzel, Modeling Missing Data in Clinical Time Series with RNNs（arXiv 2016，https://arxiv.org/abs/1606.04130 ，摘要页已读，发表于 MLHC 会议，该 venue 未核实）同样把缺失指示符作为 RNN 输入特征，结论相同。

## 3. ARMOR：A Robust Self-Supervised Framework for Root Cause Analysis in Microservices under Missing Modality

- 作者/年份/venue：Wenzhuo Qian, Hailiang Zhao, Ziqi Wang, Zhipeng Gao, Jiayi Chen, Zhiwei Ling, Shuiguang Deng；arXiv 2026-03（v3 于 2026-08 修订）；摘要页注明被 ASE '26 接收，正式出版版本未出。
- 链接：https://arxiv.org/abs/2603.25538 ；HTML 版 https://arxiv.org/html/2603.25538v2
- 核实状态：摘要页与 HTML 版方法部分已读（HTML 约后 1 万字符未读）。题名在不同版本里有变化（搜索结果里出现过 "Missing-Aware Multimodal Fusion for Unified Microservice Incident Management"），引用时需以最终版为准，ASE 版本信息未核实。
- 内容与差异：与本工作最接近的一篇。它对 metrics/logs/traces 三模态各用一个编码器，缺失模态用可学习占位向量替换，再用「观测掩码 + 自注意力 + 缺失时才加的负偏置」的门给各模态加权，之后用 GAT 沿服务调用图传播；训练目标是下一步预测（masked MSE），异常分数由预测误差与隐表示合成，再用 EVT 阈值。差异在于：ARMOR 把缺失当作要「鲁棒应对」的干扰，目标是融合表征在缺失下保持稳定；本工作把「可用性」本身当预测目标，用先验惊异度作为异常信号来源，GAF 只调制数值头，GPG 用邻居的可用性位校正可用性 logit，邻居是互信息选出的固定 3 个，不使用调用图和 GNN。
- 对定位的含义：「缺失感知的门控 + 预测式异常检测 + 服务邻居信息」这个大组合在 ARMOR 里已经出现，因此本工作不能写成在微服务场景下首次考虑缺失模态或首次引入门控。可以说的只是：在 Normal-only 的预测式先验 GRU 上，把可用性作为被预测量，并以 spec 里的具体形式（FiLM 数值头、邻居可用性门控校正可用性 logit）做受控对比。

## 4. Eadro：An End-to-End Troubleshooting Framework for Microservices on Multi-source Data

- 作者/年份/venue：Cheryl Lee, Tianyi Yang, Zhuangbin Chen, Yuxin Su, Michael R. Lyu；ICSE 2023（2023 IEEE/ACM 45th International Conference on Software Engineering）。
- 链接：https://arxiv.org/abs/2302.05092 ；DOI https://doi.org/10.1109/ICSE48619.2023.00150
- 核实状态：arXiv 摘要页与 ar5iv HTML 版（依赖建模与缺失处理段落）已读；Crossref 确认题名、会议、年份、作者。
- 内容与差异：在 Traces、Logs、KPI 上为每个服务编码，经 GLU 合成服务向量，并在由历史 trace 建出的调用图上做 GAT，再汇聚为系统状态表示，用多任务学习同时做异常检测与根因定位。缺失处理只有「无调用的时间槽补零」，并通过去掉某个源做消融，没有把可用性当作被建模的信号。差异：Eadro 的邻居信息来自显式调用图的注意力，作用于隐表示；GPG 的邻居是互信息选出的固定少量服务，信息只有可用性位，作用于可用性 logit，并带负偏置初始化的门。Eadro 是有监督/多任务，本工作是 Normal-only。
- 对定位的含义：「用服务依赖/邻居信息做异常检测」属于已有方向（Eadro 及后续 GNN 类方法）。GPG 不应表述为依赖建模的新方法，只是一个把邻居可用性低维接入的轻量校正。

## 5. ADmM：Anomaly Detection for Microservice Systems with Incomplete Metrics

- 作者/年份/venue：Zekun Zhang, Jian Wang, Bing Li, Lin Zhang, Yi Liu, Patrick Hung；ACM Transactions on the Web 20(2), 2026，DOI 10.1145/3801729。
- 链接：https://doi.org/10.1145/3801729 ；https://dl.acm.org/doi/full/10.1145/3801729
- 核实状态：**未核实**。ACM 页面两次返回 403，上述全部信息来自搜索结果摘要，卷期与作者列表没有第二个来源（卷期在不同来源的在线发表日期也不一致）。使用前需要人工在可访问的环境打开确认。
- 内容与差异（据搜索摘要）：无监督异常检测，融合日志、指标、trace，用多尺度自编码器补全缺失指标，以观测与重构的偏差为异常分数；摘要说明它假设系统已知哪些指标缺失，不去检测缺失本身；架构被描述为多尺度 CNN 加 GNN。差异：它把缺失当作要补全的干扰，本工作把「缺了什么」作为可预测、可评分的对象，邻居信息的接入方式也不同。
- 对定位的含义：「微服务 + 不完整观测 + 无监督检测」已有直接对应的工作；如果这条核实无误，本工作不能强调「处理不完整数据」这一点。

## 6. 没找到的东西

- 本次没有找到「把某服务的模态可用性/缺失模式本身作为异常信号，用统计服务先验加神经预测器」的微服务异常检测工作；也没有找到「FiLM 调制 + 先验概率 + 缺失模式条件」在时序异常检测中的直接对应。检索只覆盖了 arXiv/ACM 摘要层面和少数 HTML 全文，结果不构成不存在的证据。
- IDEA_REPORT §5 里列的 Robust Multimodal Failure Detection（AnoFusion, https://arxiv.org/abs/2305.18985 ，Zhao 等 2023，摘要页已读）：摘要只提到 GTN 建模多模态关系，GAT+GRU 处理动态数据，没有说明缺失处理，故没有单列。Pi-Transformer、Normality Prior Guided 网络、Latent SDEs 本次未核对，不引用。

## 定位建议

1. 本工作只定位为：在 Normal-only 的预测式先验 GRU 上，给数值头加可用性条件的 FiLM 调制（GAF），以及给可用性 logit 加固定邻居的可用性门控校正（GPG）；两者都是对既有结构（FiLM、缺失模式作信息、门控融合、依赖/邻居信息）的组合使用。
2. 不写「首次」，不写缺失模态或服务依赖是新问题；ARMOR、Eadro、ADmM 已覆盖这些方向，且 ARMOR 与本工作在「缺失感知门控 + 预测式检测」上最接近，必须在相关工作里正面写出差异。
3. 必须诚实说明：GAF 的条件信息在 GRU 输入里已有，增益可能只是乘法交互（B2 控制用来区分）；GPG 的邻居是互信息选出的 m=3，没有与调用图/GNN 方法比较；所有结论基于单个评价 Normal 与 8 个有正窗的故障 Case，属探索性，而且本工作没有与 ARMOR、Eadro、ADmM 做过实验对比。
4. 引用时 ADmM 必须在核实前标「未核实」，ARMOR 需要以最终出版版本核对题名与 venue。
