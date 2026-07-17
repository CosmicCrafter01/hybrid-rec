## ADDED Requirements

### Requirement: 全库评测
评测 SHALL 在**完整 catalog** 上进行,不得使用采样负例近似。

理由:采样负例会系统性高估 Recall,且高估幅度随 catalog 规模与采样分布变化。本项目后续
要做 head/mid/tail 分桶与双路融合,两者都改变有效候选分布,采样近似下这些对比全部失真。

#### Scenario: 稠密召回在全 catalog 上排名
- **WHEN** dense 召回对 N 条历史评测
- **THEN** 打分 SHALL 覆盖 catalog 中全部 item,不得只对采样子集打分

#### Scenario: 拒绝采样负例入口
- **WHEN** 调用方试图传入负例采样数等近似参数
- **THEN** 评测接口 SHALL 不提供该参数(协议层面排除,而非运行期告警)

### Requirement: 评测结果自述协议
`EvalReport` SHALL 携带 `protocol`(如 `full_catalog`)与 `data_source`(如 `fixture` /
`amazon_beauty`)字段,使不同协议、不同数据源的数字无法被静默混进同一张表。

理由:SIDA 的教训是不同解码协议的 Recall 曾被混在同一张相关性表里,把协议缺陷读成了
容量结论。数字必须能自证其来路。

#### Scenario: fixture 报告自述来源
- **WHEN** 在 fixture 数据上评测
- **THEN** `EvalReport.data_source` SHALL 为 `"fixture"`
- **AND** 该报告 SHALL NOT 被用于任何对外声称的效果数字

#### Scenario: 协议字段随报告落盘
- **WHEN** 评测报告序列化为 JSON
- **THEN** `protocol` 与 `data_source` SHALL 一并落盘,不得省略

### Requirement: Recall@K 与 NDCG@K
评测 SHALL 报告 `recall_at_k` 与 `ndcg_at_k`,两者 SHALL 使用相同的 top-K 口径。

本项目为 next-item 场景,每条样本仅一个正例,故 Recall@K 等价于 HitRate@K;
NDCG@K 在单正例下退化为 `1/log2(rank+2)`。此等价关系 SHALL 在实现中注明,
避免日后误以为报了两个独立信号。

#### Scenario: 单正例下的等价关系
- **WHEN** 每条样本仅一个正例且命中于位置 `r`(0-indexed)
- **THEN** 该样本对 Recall 的贡献 SHALL 为 1.0,对 NDCG 的贡献 SHALL 为 `1/log2(r+2)`

#### Scenario: 未命中样本
- **WHEN** 正例不在 top-K 内
- **THEN** 该样本对 Recall 与 NDCG 的贡献 SHALL 均为 0.0
