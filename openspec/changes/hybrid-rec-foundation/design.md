## Context

两路召回的表示天差地别:dense 直接在 item 空间打分,generative 在 SID 空间自回归生成。
本变更要在它们之上架一层共同契约,且这层契约必须窄到两路都能诚实实现,又宽到融合能用。

## Decisions

### D1:契约的输出是 item id,不是 SID

**决定**:`Retriever.retrieve(histories, k) -> (N, k) item id 数组`。

**理由**:SID 是 generative 的内部编码,dense 根本没有 SID。若契约输出 SID,dense 得
硬造一个;若契约输出"各自的原生表示",两路无法比较。item id 是两路唯一的共同语言。

**代价**:generative 必须在内部完成 SID → item 解析,包括碰撞消歧。这把碰撞的代价
显式压在 generative 一侧 —— 这是**正确的归属**:碰撞本就是语义 ID 方案的固有成本,
不该在评测口径里被藏掉。

### D2:碰撞消歧策略必须显式,且默认不作弊

**决定**:`SIDResolver` 提供 `random` / `popularity` 两种策略,**无默认回退到"看答案"**。

**理由**:一个 SID 若对应 g 个 item,把 g 个全填进候选、只要目标在其中就算命中,等于
用碰撞换 Recall —— 这正是 SIDA 里 `strict` vs `random` resolver 想暴露的作弊面。
本仓库的 resolver 必须在**不看 target** 的前提下决定填哪个 item,因此:

- `random`:组内均匀随机取(可复现,受 seed 控制),期望贡献 1/g;
- `popularity`:组内按训练集热度取 top —— 一个真实系统会做的事。

`strict`(g>1 直接判无法解析)在本仓库作为**诊断模式**保留,不作为线上策略。

### D3:全库评测,不做采样负例

**决定**:`evaluate(retriever, dataset, k)` 在完整 catalog 上排名。

**理由**:采样负例(如经典的 99 负例 + 1 正例)会把 Recall@10 系统性抬高一个量级以上,
且抬高幅度依赖 catalog 大小与采样分布。本项目后续要做 head/mid/tail 分桶与双路融合,
两者都会改变有效候选分布 —— 采样近似下这些对比全部失真。

**代价**:全库评测更慢。dense 是一次矩阵乘(可接受);generative 本就是 beam search,
复杂度与 catalog 无关。所以代价其实很小 —— 这个"贵"是想象出来的。

### D4:`illegal_sid_rate` 与 Recall 同口径,无目录时为 NaN

**决定**:沿用 SIDA #2 的口径 —— 只看 top-K,且无法测量时报 NaN。

**理由**:同口径两者才可互相解释("Recall 低是因为 K 个位置里有 x% 是非法 SID")。
NaN 而非 0.0 是因为"没测"与"测了没有"是两件事,后者是结论,前者不是。本仓库 trie
自带,理论上 `illegal_sid_rate` 恒为 0,但**仍然要测** —— 一个恒为 0 的指标若某天不为 0,
那正是最该被看见的时刻。SIDA 的 `decoding_failure_rate` 恒为 0 却无人怀疑,教训就在这。

### D5:抄代码而非依赖 SIDA

**决定**:RQ-VAE / SIDTrie / 数据链路由 SIDA 抄来改写,不 import、不 submodule。

**理由**:SIDA 是上游别人的项目,本仓库是简历项目,二者演进节奏与目标不同。依赖会让
本仓库被上游签名变更牵着走,fork 则会让"往上游发通用修复"与"加本地业务代码"两个目标
挤在一个分支树里。

**代价**:上游修复需人工搬运,且两边会漂移。接受 —— 抄过来的代码本就要按本项目需要改写
(如 generative 要输出 item 而非 SID),同步反而是负担。

**边界**:抄来的模块在文件头注明来源与改写点,避免日后误以为是原创或误以为能同步。

## Risks / Trade-offs

- **风险:contract 过窄,融合时发现不够用。** 缓解:`RetrievalResult` 除 item id 外
  带 `scores`,融合(RRF / 加权)需要的分数已在契约内。若后续需要更多信号,扩展契约
  是加字段,不是推翻;
- **风险:dense 太弱,让"融合有增益"变成廉价结论。** 缓解:dense 必须在同一把尺子下
  报数并写进 README。一个弱基线打不出的增益不叫增益 —— 这条要在 fusion 变更里被
  显式检查,本变更先把数字口径备好;
- **风险:fixture 上跑通被误当成"系统能用"。** 缓解:`EvalReport` 带 `data_source` 字段;
  fixture 产出的报告 SHALL 自述其为 fixture,任何 README/简历数字不得引用 fixture 报告。

## Migration Plan

新仓库,无迁移。SIDA 侧不受影响(本仓库不改 SIDA)。

## Open Questions

- generative 的 backbone 是否需要从 GRU 换 T5?**待 trie 约束下的实测 Recall 量级回答**,
  不在本变更内决定;
- resolver 默认策略取 `random` 还是 `popularity`?本变更两者都实现,默认 `popularity`
  (更接近真实系统),但 A/B 对照实验应两者都报 —— 因为 `random` 才是碰撞代价的无偏估计。
