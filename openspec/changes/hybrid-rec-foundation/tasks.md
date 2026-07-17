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

## 11. 真实数据链路(脚本已就绪,数据未下载)
- [x] 11.1 `scripts/prepare_amazon.py`:原始 reviews gz → data/cache/
      - **改写点**:删 `--split-seed`(时间切分无随机性,是假旋钮)
      - **改写点**:`--count-scope` 默认改 `all`(通行 5-core 定义;SIDA 默认 train
        会把 train 期交互不足的 item 整个踢出 catalog)
      - **新增** `--split-mode`:`leave_one_out`(默认,文献通行) / `global_temporal`(严格无穿越)
      - 先过滤 item 再切分(反了会让 leave_one_out 的 test 那条被滤掉,split 与 catalog 对不上)
- [x] 11.2 `scripts/build_embeddings.py`:评论文本 → item embedding
      - **改写点**:真做 SVD(SIDA docstring 写 "TF-IDF + 随机 SVD" 但代码里无 SVD,
        只是随机投影 —— 文档超前于实现)
      - **改写点**:`--allow-leakage` 真的是闸门(SIDA 同名开关是空的,加不加都退回全量)
      - **改写点**:防泄漏改用**按 split 精确排除**,不用 `train_time_max` 全局时间截断
        (后者在 leave_one_out 下无意义,因为 train 跨越整条时间轴)
      - randomized SVD 而非 `scipy.svds`:ARPACK 在秩亏输入上会 `Fatal Python error:
        Aborted` 打死解释器,而秩亏在文本覆盖差时完全可能发生
- [x] 11.3 脚本端到端测试(合成 reviews gz,不需真实数据集)
- [ ] 11.4 **下载真实 Amazon Beauty 并跑通**(未做:数据未下载)

## 12. 真实路径修复(由 11.3 的测试逼出)
- [x] 12.1 `sequences.py` 的 `int(user_id)` → 真实 reviewerID 是字符串,整条真实数据
      路径本是断的。改为不做类型转换,只当不透明分组键
- [x] 12.2 **根因**:fixture 的 user_id 用 i8,真实数据用字符串 → fixture 声称验证了
      控制流,却没验证真实数据会走的那条。fixture 改用 `U64` 字符串,与 reviewerID 同型

## 13. 可复现性修复(A/B 对照的地基;由真实数据报告暴露)
- [x] 13.1 **诊断**:真实数据上"同 sid_a 同 seed 跑出不同码本"。定位到两个来源:
      ①`RQVAE.__init__` 参数初始化未 seed(seed 只在 fit,而 encoder MLP/codebooks
      在构造时用全局 RNG)②CPU intra-op 多线程的浮点归约顺序。
      **报告的诊断错了**:它归因为"torch 后端原子加顺序"(那是 CUDA 归约),
      开的药 `torch.use_deterministic_algorithms` 修不了 ①这一半
- [x] 13.2 `RQVAE.__init__` 加 `seed` 参数,建层前 `torch.manual_seed` → 修 ①
- [x] 13.3 新增 `src/hybrid_rec/determinism.py`:`set_determinism(seed, single_thread=True)`,
      实验入口调用。单线程 → 修 ②(实测单线程下 RQVAE 两次出同一码本)
- [x] 13.4 冒烟脚本入口调用 `set_determinism`,RQVAE 构造传 `seed`
- [x] 13.5 回归测试:同 seed 两次出同一码本(墓碑)+ 不同 init seed 出不同码本
      (证明 seed 真作用于参数初始化,不是碰巧一致)
- [x] 13.6 验证:冒烟脚本两次跑 codebook_usage/recall 逐位一致

## 后续变更(不在本变更内)
- 下载真实 Amazon Beauty 数据并入库(**当前不在本机**,报告是别处跑的)
- A/B 对照实验:SIDA 判"好"的 sid_a vs 判"差"的 sid_b,看下游排序是否对得上
- leave_one_out 与 global_temporal 两个口径都报(前者与文献对话,后者证明严格口径下结论仍成立)
- 双路融合(RRF / 加权)
- 粗排 → 精排
- LLM 语义增强
- T5 backbone(**仅当** trie 约束下真实 Recall 量级不够时才考虑)
