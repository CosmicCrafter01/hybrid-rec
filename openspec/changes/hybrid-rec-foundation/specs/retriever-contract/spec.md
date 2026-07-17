## ADDED Requirements

### Requirement: 统一 Retriever 契约
系统 SHALL 定义统一的召回抽象 `Retriever`,其 `retrieve(histories, k)` SHALL 接受用户历史
(item id 序列)并返回 `RetrievalResult`,内含 **item id** 排序列表与对应分数。

稠密召回与生成式召回 SHALL 均实现该契约,使两路在同一比较对象(item)上可比。

#### Scenario: 两路输出同构
- **WHEN** dense 与 generative 对同一批历史各自 `retrieve(histories, k=10)`
- **THEN** 两者返回的 item id 数组 SHALL 具有相同 shape `(N, k)` 与相同 dtype
- **AND** 两者的 item id SHALL 取自同一 catalog 的合法 id 空间

#### Scenario: SID 不泄漏到契约外
- **WHEN** generative 召回完成
- **THEN** `RetrievalResult` SHALL 不含任何 SID 字段;SID → item 的解析 SHALL 已在内部完成

#### Scenario: 候选不足时补齐语义明确
- **WHEN** 某条历史的可用候选少于 k
- **THEN** 缺位 SHALL 以哨兵值 `-1` 填充(而非静默重复或随机填真实 item)
- **AND** 评测 SHALL 将 `-1` 视为未命中,不得将其计为合法候选

### Requirement: 分数随候选返回
`RetrievalResult` SHALL 携带与 item id 对齐的 `scores`,供后续融合(如加权 / RRF)使用。

理由:融合若需回头向召回要分数,契约就得推翻重来;分数在契约内是廉价的前瞻。

#### Scenario: 分数与候选对齐
- **WHEN** 任一路返回 `(N, k)` 的 item id
- **THEN** `scores` SHALL 为同 shape 的数组,且 `scores[i][j]` SHALL 对应 `item_ids[i][j]`
- **AND** 每行分数 SHALL 按降序排列(与 item id 的排序一致)

#### Scenario: 哨兵位分数不可比
- **WHEN** 候选位为哨兵 `-1`
- **THEN** 该位分数 SHALL 为 `-inf`,以免补位在融合时被当成弱正例参与打分
