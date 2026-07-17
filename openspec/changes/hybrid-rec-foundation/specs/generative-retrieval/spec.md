## ADDED Requirements

### Requirement: Trie 约束解码
生成式召回 SHALL 以合法 SID 目录构建的前缀树约束 beam search:每步 logits SHALL 被掩码到
"当前前缀在目录中的合法后继码"。

理由:无约束解码在 `codebook_size ** n_levels` 的全空间取 topk,而合法 SID 只有 `n_items` 个
(cb=1024/L=3 时约 1.07e9 vs 8.5e3)。beam 位置几乎全被"形状合法但不对应任何 item"的 SID
占满。这是解码协议缺陷,与生成器容量无关。本仓库自建仓即带约束,不重演"约束写进文档却未实现"。

#### Scenario: 约束后候选必合法
- **WHEN** 以目录 trie 约束解码
- **THEN** 每个候选 SID SHALL 存在于合法目录中

#### Scenario: 前缀无合法后继
- **WHEN** 某 beam 的前缀在目录中无合法后继码
- **THEN** 该 beam SHALL 被丢弃,而非退回全码本取 topk

### Requirement: 非法 SID 率始终可观测
生成式召回 SHALL 报告 `illegal_sid_rate` —— top-K 候选中不属于合法目录的比例,
SHALL 与 Recall 同口径(均只看 top-K)。

即便约束解码下该值理论恒为 0,仍 SHALL 计算并上报。一个恒为 0 的指标若某天不为 0,
正是最该被看见的时刻;SIDA 的 `decoding_failure_rate` 恒为 0 却无人怀疑,教训在此。

#### Scenario: 约束模式下非法率为零
- **WHEN** 启用 trie 约束解码
- **THEN** `illegal_sid_rate` SHALL 等于 0.0

#### Scenario: 无约束模式暴露非法候选
- **WHEN** 显式关闭约束(诊断用)且解码空间远大于合法 SID 数
- **THEN** `illegal_sid_rate` SHALL 大于 0

#### Scenario: 无目录时不臆造数值
- **WHEN** 未提供合法 SID 目录
- **THEN** `illegal_sid_rate` SHALL 为 NaN 而非 0.0

### Requirement: SID 到 item 的解析不得看答案
`SIDResolver` SHALL 在**不访问 target** 的前提下,把命中的 SID 解析为具体 item。

理由:一个 SID 对应 g 个 item 时,若把 g 个全填进候选、目标在其中即算命中,等于用碰撞
换 Recall。碰撞是语义 ID 方案的固有成本,SHALL NOT 在评测口径里被藏掉。

#### Scenario: random 策略的期望
- **WHEN** 目标 SID 的碰撞组大小为 g,以 `random` 策略解析
- **THEN** 命中该 item 的期望概率 SHALL 为 `1/g`

#### Scenario: 策略可复现
- **WHEN** 以相同 seed 两次运行 `random` 解析
- **THEN** 两次结果 SHALL 完全一致

#### Scenario: resolver 不得接收 target
- **WHEN** 调用 resolver 解析 SID
- **THEN** 其接口 SHALL NOT 接受 target/label 参数(协议层面排除作弊,而非靠自觉)
