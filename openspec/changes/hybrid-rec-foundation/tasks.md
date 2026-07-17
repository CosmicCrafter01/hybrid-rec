# Tasks: hybrid-rec-foundation

## 1. 仓库骨架
- [x] 1.1 目录结构 + `git init`
- [x] 1.2 `openspec/config.yaml` + 本变更的 proposal / design / specs
- [x] 1.3 `pyproject.toml` / `requirements.txt` / `.gitignore`
      (pytest 配置并入 pyproject 的 `[tool.pytest.ini_options]`,不另立 pytest.ini)
- [x] 1.4 `README.md`(含"抄自 SIDA 且不再同步"的声明与命名纪律)

## 2. 数据层(抄自 SIDA 并改写)
- [x] 2.1 `data/fixture.py`:tiny Amazon-like fixture(交互 / metadata / split / popularity)
- [x] 2.2 `data/amazon.py`:`prepare_amazon` 两源(fixture / prepared)
      —— **改写点**:砍掉 SIDA 的 legacy `precomputed` 分支与"按比例近似切分"退化路径
      (后者在计数口径错位时会静默切错,新仓库无旧缓存需兼容)
- [x] 2.3 `data/sequences.py`:`SequenceDataset` —— **改写点**:history/target 存 item id 而非 SID
      (契约要求输出 item;SID 由 generative 内部查表)

## 3. SID 层
- [x] 3.1 `sid/rqvae.py`:RQ-VAE 多级残差量化(+ 新增 `codebook_usage` 坍缩诊断)
- [x] 3.2 `sid/trie.py`:`SIDTrie`(建仓即带,含 SIDA #2 的修复)
- [x] 3.3 `sid/resolver.py`:**新写** —— `SIDResolver`,popularity / random / strict 策略,
      接口不接受 target

## 4. Retriever 契约
- [x] 4.1 `retrieval/base.py`:`Retriever` 抽象 + `RetrievalResult`(item_ids / scores / diagnostics)
- [x] 4.2 哨兵 `-1` 补位语义 + `-inf` 分数

## 5. 稠密召回
- [x] 5.1 `retrieval/dense.py`:双塔 + in-batch 负例训练
- [x] 5.2 全 catalog 内积检索

## 6. 生成式召回
- [x] 6.1 `retrieval/generative.py`:history encoder + GRU 解码器(抄自 SIDA 并改写)
- [x] 6.2 trie 约束 beam search(**默认开启**;`constrained=False` 仅作诊断出口)
- [x] 6.3 `illegal_sid_rate` 观测(与 top-K 同口径;无候选 → NaN)
- [x] 6.4 **改写点**:解码出 SID 后经 resolver 解析为 item,对外只暴露 item

## 7. 评测协议
- [x] 7.1 `evaluation/metrics.py`:Recall@K / NDCG@K(单正例等价关系写进 docstring)
- [x] 7.2 `evaluation/protocol.py`:`evaluate()` + `EvalReport`(protocol / data_source 自述)
- [x] 7.3 哨兵 `-1` 不得计为命中

## 8. 配置注册表
- [x] 8.1 `configs/sid_a.yaml` / `configs/sid_b.yaml`(含 `sida_verdict` / `verdict_basis`)
- [x] 8.2 `config.py`:按名加载,未知名报错并列出可用名
      —— **偏离原计划**:原定放 `sid/registry.py`,但它要产出 `GenerativeConfig` 即依赖
      retrieval 层,而 retrieval 依赖 sid 层 → 循环 import。移到顶层,使分层单向:
      config → {retrieval, sid},retrieval → sid

## 9. 测试(46 passed)
- [x] 9.1 契约:两路输出同构(shape / dtype / id 空间)
- [x] 9.2 契约:generative 结果不含 SID 字段
- [x] 9.3 trie:约束后候选必合法 + 无约束确实泄漏非法(互为反证)
- [x] 9.4 resolver:random 策略 1/g 期望 + 同 seed 可复现 + 签名不含 target
- [x] 9.5 评测:单正例下 NDCG 等价关系 + 哨兵不计命中
- [x] 9.6 评测:`EvalReport` 自述 fixture 来源 + NaN 不被换成 0
- [x] 9.7 配置:未知名报错并列可用名
- [x] 9.8 端到端:`scripts/run_foundation_smoke.py` 两路跑通并产出报告

## 10. 收尾
- [x] 10.1 全量测试绿(46 passed)
- [x] 10.2 首次提交

## 后续变更(不在本变更内)
- 真实 Amazon Beauty 入库(`scripts/prepare_amazon.py` + `build_embeddings.py`)
- A/B 对照实验:SIDA 判"好"的 sid_a vs 判"差"的 sid_b,看下游排序是否对得上
- 双路融合(RRF / 加权)
- 粗排 → 精排
- LLM 语义增强
- T5 backbone(**仅当** trie 约束下真实 Recall 量级不够时才考虑)
