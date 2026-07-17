"""融合对照:dense / generative / RRF 融合 三者的全库 Recall。

3a 已证明两路有互补(gen 88 个独占命中,并集 0.064 > dense 0.043)。本脚本把 RRF 融合
真正跑出来,坐实"融合 > 任一单路"这个正面结果 —— 这是简历里"融合突破稠密基线"那条 bullet
的数字来源。

fixture 不承载结论,真实数字在 Amazon Beauty 上跑(source="prepared")。
可叠加协同 resolver(strategy="cooccurrence")进一步抬 generative,融合上界再升。

    python scripts/exp_fusion.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rec.data import build_sequence_dataset, prepare_amazon  # noqa: E402
from hybrid_rec.determinism import set_determinism                  # noqa: E402
from hybrid_rec.evaluation import evaluate                          # noqa: E402
from hybrid_rec.retrieval import (                                  # noqa: E402
    DenseConfig, DenseRetriever, FusionRetriever, GenerativeConfig, GenerativeRetriever,
)
from hybrid_rec.sid import RQVAE, SIDResolver                       # noqa: E402

EXCLUDE_HISTORY = False   # 两路 + 融合必须一致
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
    resolver = SIDResolver(sid_codes, popularity=prep.popularity, strategy="popularity", seed=0)

    dense = DenseRetriever(prep.embeddings, DenseConfig(epochs=10, seed=0),
                           exclude_history=EXCLUDE_HISTORY).fit(train.history, train.target)
    gen = GenerativeRetriever(sid_codes, resolver,
                              GenerativeConfig(codebook_size=64, n_levels=3, epochs=20, beam_width=50, seed=0),
                              constrained=True, exclude_history=EXCLUDE_HISTORY).fit(train.history, train.target)
    fusion = FusionRetriever([dense, gen], candidate_depth=50)

    print(f"[data] source={prep.data_source} n_items={prep.n_items} test={len(test)}\n")
    rows = []
    for r in (dense, gen, fusion):
        rep = evaluate(r, test, n_items=prep.n_items, data_source=prep.data_source, k=K)
        rows.append((r.name, rep.metrics[f"recall_at_{K}"], rep.metrics[f"ndcg_at_{K}"]))
        print(f"  {r.name:32s} Recall@{K}={rows[-1][1]:.4f}  NDCG@{K}={rows[-1][2]:.4f}")

    best_single = max(rows[0][1], rows[1][1])
    fused_recall = rows[2][1]
    lift = (fused_recall / best_single - 1) * 100 if best_single > 0 else float("nan")
    print(f"\n  融合 vs 最强单路: {fused_recall:.4f} vs {best_single:.4f} ({lift:+.1f}%)")
    print("  判据:融合 > 最强单路 才算互补被利用上。fixture 不承载结论,真实数字见 Amazon Beauty。")


if __name__ == "__main__":
    main()
