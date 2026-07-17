## Why

本项目要做的是"融合稠密检索与生成式召回"。融合的前提是**两路可比**;可比的前提是
**同一把尺子**。所以地基不是任何一路召回,而是尺子本身。

如果 dense 用采样负例算 Recall、generative 用全库算,或者 dense 输出 item 而
generative 只输出 SID 就直接比,那么后面所有的"融合有增益""A 配置优于 B"都不可解释
——增益到底来自方法还是来自口径差异,永远说不清。SIDA 审计里最贵的一课正是这个:
下游 Recall 派生列混进相关性表,把"离线指标预测下游"证成了同义反复;而这次的
"假反向",根因是 generative 那一路的解码协议缺陷从未被任何指标覆盖,却被当成
生成器容量结论解读了几个月。

两条教训指向同一个结论:**先把契约和度量钉死,再写模型**。

## What Changes

### 1. Retriever 契约(本变更的核心)

定义统一抽象:输入用户历史(item id 序列),输出 **item id 排序列表**。

关键约束:**generative 一路必须在契约内部完成 SID → item 的解析**,对外只暴露 item。
SID 是 generative 的内部表示,不是系统的接口。若让 SID 泄漏到契约外,dense 与
generative 就没有共同的比较对象,融合也无从谈起。

### 2. 全库评测协议

`evaluation/protocol.py`:在**完整 catalog** 上评 Recall@K / NDCG@K,不做采样负例近似。

- 采样负例会系统性高估 Recall,且高估幅度随 catalog 大小变化 —— 两路 catalog 相同
  时尚可比,一旦后续做分桶(head/mid/tail)就会失真;
- 评测结果 SHALL 自述协议(`EvalReport.protocol`),使不同协议的数字无法被混进同一张表。

### 3. 两路召回

- `retrieval/dense.py`:双塔 —— item 塔编码内容 embedding,user 塔编码历史(mean-pool
  + MLP),内积检索。刻意简单:它是**基线**,不是卖点;
- `retrieval/generative.py`:RQ-VAE SID + 自回归解码,**trie 约束**在合法 SID 前缀空间内,
  再经 resolver 解析到 item。带 `illegal_sid_rate` 观测。

### 4. SID 层

`sid/rqvae.py` + `sid/trie.py`:由 SIDA 抄来并改写。trie 自建仓即带,不重演"约束写进
文档但没实现"的老路。

### 5. 配置 A/B

`configs/sid_a.yaml`(SIDA 判"好")与 `configs/sid_b.yaml`(SIDA 判"差")+ 注册表。
本变更只落**配置与加载**,不跑对照实验 —— 但结构先立住,让后续实验有处可放。

## Non-Goals

明确不在本变更内:

- **双路融合**(fusion):契约立住之后才谈得上,独立变更;
- **粗排 / 精排**:召回之后的事,独立变更;
- **LLM 语义增强**:独立变更;
- **T5 backbone**:generative 先用 GRU 跑通契约。是否需要 T5,取决于 trie 约束下
  Recall 的实测量级 —— 这是经验问题,现在决定就是拍脑袋;
- **跑 A/B 对照实验并给结论**:本变更只落配置结构,不跑、不报数;
- **真实 Amazon 数据入库**:本变更靠 fixture 跑通控制流,真实数据由 `scripts/prepare_amazon.py`
  在后续变更补(本机当前无 `data/cache` 缓存)。

## Impact

- 新增仓库 `hybrid-rec`,与 SIDA 完全独立;
- 抄来并改写的模块(RQ-VAE / SIDTrie / Amazon 数据链路 / SID 生成器)**不再与 SIDA 同步**
  —— 这是有意的取舍:换来自主演进权,代价是上游修复需人工搬运。SIDA 的 trie 修复
  (rokyky/semantic-id-audit#2)已在本仓库建仓时并入;
- 本变更**不宣称**任何 Recall 数字。契约与度量是机制,效果由后续实验回答。
