"""双路召回服务端到端:服务指标(p95/QPS/内存)+ 健康监控 + 候选预算的 Recall-延迟帕累托。

把"两路模型 + 融合"组装成一条真实召回链路(检索→过滤→去重→RRF→兜底),并产出线上系统
关心的东西:单请求延迟分位、吞吐、索引内存、链路健康面板。同时扫候选预算(candidate_depth,
即每路召回深度)得 Recall-延迟帕累托——这把"beam 扫描"从刷分升级成"延迟约束下的系统调优"。

⚠️ 延迟绝对值依赖硬件与数据规模,fixture/CPU 上不承载结论;这里保证的是**测量机制正确**。
真实延迟画像需在目标硬件 + Amazon Beauty 上跑(把 source="fixture" 换成 "prepared")。

    python scripts/exp_recall_service.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from hybrid_rec.data import build_sequence_dataset, prepare_amazon  # noqa: E402
from hybrid_rec.determinism import set_determinism                  # noqa: E402
from hybrid_rec.evaluation import recall_at_k                       # noqa: E402
from hybrid_rec.retrieval import DenseConfig, DenseRetriever, GenerativeConfig, GenerativeRetriever  # noqa: E402
from hybrid_rec.sid import RQVAE, SIDResolver, build_cooccurrence   # noqa: E402
from hybrid_rec.service import RecallService, build_dense_index, health_report  # noqa: E402

EXCLUDE_HISTORY = False
K = 10


def main() -> None:
    set_determinism(seed=42)
    prep = prepare_amazon(source="fixture", n_items=400, n_users=250,
                          interactions_per_user=16, dim=32, seed=0)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=5)
    test = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=5)

    rq = RQVAE(in_dim=prep.embeddings.shape[1], latent_dim=16, codebook_size=64, n_levels=3, seed=42)
    rq.fit(prep.embeddings, epochs=30, seed=42)
    sid_codes = rq.assign_ids(prep.embeddings)
    cooc = build_cooccurrence(prep.interactions, prep.split["train"], n_items=prep.n_items, window=5)
    resolver = SIDResolver(sid_codes, popularity=prep.popularity, strategy="cooccurrence",
                           seed=0, cooccurrence=cooc)

    dense = DenseRetriever(prep.embeddings, DenseConfig(epochs=10, seed=0),
                           exclude_history=EXCLUDE_HISTORY).fit(train.history, train.target)
    gen = GenerativeRetriever(sid_codes, resolver,
                              GenerativeConfig(codebook_size=64, n_levels=3, epochs=20, beam_width=50, seed=0),
                              constrained=True, exclude_history=EXCLUDE_HISTORY).fit(train.history, train.target)

    index = build_dense_index(prep.embeddings, use_faiss=True)   # 装了 faiss 用之,否则 numpy
    footprint_mb = index.footprint_bytes() / 1e6
    print(f"[data] source={prep.data_source} n_items={prep.n_items} test={len(test)}")
    print(f"[index] backend={index.backend} footprint={footprint_mb:.3f} MB\n")

    # --- 服务链路 + 服务指标 ---
    svc = RecallService(dense, gen, candidate_depth=50, weights=(1.0, 1.0),
                        exclude_history=EXCLUDE_HISTORY, index_footprint_mb=footprint_mb)
    items, metrics = svc.serve_batch(test.history, k=K)
    print("=== 服务指标 ===")
    print(f"  {metrics}")
    print(f"  端到端 Recall@{K} = {recall_at_k(items, test.target, K):.4f}")

    # --- 健康监控面板 ---
    d_ids = dense.retrieve(test.history, k=K).item_ids
    g_res = gen.retrieve(test.history, k=K)
    rep = health_report(
        dense_ids=d_ids, gen_ids=g_res.item_ids, targets=test.target,
        illegal_sid_rate=g_res.diagnostics.get("illegal_sid_rate", float("nan")),
        collision_rate=resolver.collision_rate,
        codebook_usage=rq.codebook_usage(sid_codes),
        empty_recall_rate=metrics.empty_rate, fallback_rate=metrics.fallback_rate,
    )
    print("\n=== 召回链路健康面板 ===")
    print(f"  {rep}")

    # --- 候选预算(depth)的 Recall-延迟帕累托 ---
    print("\n=== Recall-延迟帕累托(candidate_depth 即每路召回预算)===")
    print("  depth   p95延迟(ms)   Recall@10")
    for depth in (10, 20, 50):
        s = RecallService(dense, gen, candidate_depth=depth, exclude_history=EXCLUDE_HISTORY)
        it, m = s.serve_batch(test.history, k=K)
        print(f"  {depth:>4}    {m.latency_p95_ms:>8.2f}     {recall_at_k(it, test.target, K):.4f}")

    print("\n注:fixture 不承载结论,延迟绝对值依赖硬件/规模。真实画像在 Amazon Beauty + 目标硬件上跑。")


if __name__ == "__main__":
    main()
