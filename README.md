# hybrid-rec

融合稠密检索与生成式召回的商品推荐系统(Amazon Reviews / Beauty)。

两路召回:

- **dense**:双塔 —— item 塔编码内容 embedding,user 塔编码历史,全 catalog 内积检索;
- **generative**:RQ-VAE 把 item 量化成多级语义 ID(SID),自回归生成 SID,
  **trie 约束**在合法 SID 前缀空间内解码,再由 resolver 解析到具体 item。

## 地基:一把尺子

融合的前提是两路可比;可比的前提是同一把尺子。所以本仓库先钉死两件事,再写模型:

1. **Retriever 契约** —— 输入用户历史(item id),输出 **item id** 排序列表。
   generative 必须在内部完成 SID → item 解析;SID 是它的内部表示,不是系统接口。
   若让 SID 泄漏到契约外,dense 与 generative 就没有共同的比较对象;
2. **全库评测协议** —— 在完整 catalog 上算 Recall@K / NDCG@K,**不提供**采样负例入口。
   采样负例会系统性高估 Recall,且高估幅度随 catalog 规模变化,后续做分桶与融合时全部失真。

报告自述 `protocol` 与 `data_source`,使不同协议、不同数据源的数字无法被静默混进同一张表。

## 快速开始

```bash
pip install -r requirements.txt
python scripts/run_foundation_smoke.py    # fixture 冒烟:两路各自跑通
python -m pytest tests/ -q                # 46 tests
```

冒烟脚本跑在 fixture(随机 embedding + 随机交互)上,`is_reportable=False`。
**fixture 的数字不承载任何结论**,它只证明控制流通了。真实结论需要 `data/cache/`
下的 Amazon Beauty —— 本机当前无该缓存。

## 与 semantic-id-audit(SIDA)的关系

[rokyky/semantic-id-audit](https://github.com/rokyky/semantic-id-audit) 是语义 ID 的
**离线诊断工具**,本仓库是被诊断的**下游系统**。二者靠实验对照关联,**不靠代码依赖**。

`sid/rqvae.py`、`sid/trie.py`、`data/amazon.py`、`retrieval/generative.py` 的部分实现
**抄自 SIDA 并改写**,建仓后不再同步。各文件头注明了来源与改写点。这是有意的取舍:
换来自主演进权,代价是上游修复需人工搬运。

`configs/sid_a.yaml`(SIDA 判"好")与 `configs/sid_b.yaml`(判"差")成对存在。
少于两个就没有对照,"离线诊断能筛配置"就是空口。**配置里的 `sida_verdict` 只是预判,
不是结果** —— 下游是否验证了它,由实验回答,配置文件无权宣称自己是对的。

## 命名纪律

generative 一路是 **TIGER-style**(RQ-VAE 语义 ID + 自回归生成 + trie 约束 beam search),
backbone 是 GRU 不是 T5。它**不是 "TIGER 复现"**,也不得被这样称呼。

## 工程纪律

以下几条来自 SIDA 的审计教训,不可退让:

- **无法测量的量报 NaN,绝不报 0.0**。"没测"不能被读成"没问题"。
  SIDA 的 `decoding_failure_rate` 恒为 0 却无人怀疑,代价是几个月的错误归因;
- **恒为 0 的指标也要测**。`illegal_sid_rate` 在 trie 约束下理论恒为 0 —— 但它若某天
  不为 0,那正是最该被看见的时刻;
- **resolver 不得看答案**。`resolve()` 的签名里没有 target,协议层排除作弊,不靠自觉。
  一个 SID 对应 g 个 item 时把 g 个全填进候选,等于用碰撞换 Recall;
- **候选不足补哨兵 `-1`,不补真实 item**。随便补一个蒙中就是白送 Recall;
- **未知配置名报错,不静默回退默认值**。静默回退最坏:实验照跑、数字照出,
  但跑的不是你以为的那套配置;
- **文档不得超前于实现**。未实现的能力不写进"协议"。

## 当前状态

已完成 `openspec/changes/hybrid-rec-foundation`:契约、评测协议、两路召回、SID 层、配置注册表。

**尚未做**(各自独立变更):双路融合、粗排/精排、LLM 语义增强、T5 backbone、
真实 Amazon 数据入库、A/B 对照实验。

generative 是否需要换 T5,取决于 trie 约束下真实数据上 Recall 的实测量级 ——
这是经验问题,现在决定就是拍脑袋。
