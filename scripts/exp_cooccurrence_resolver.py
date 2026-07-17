"""协同共现 resolver 对照:popularity vs cooccurrence。

context resolver(content 消歧)在真实数据上 Δ=0.0% 彻底失败。协同共现用**正交于 content
的行为信号**(item-item 共现),是"不碰码本、天花板够(gradient 码本 SID recall 12.9% > dense
4.3%)"的最后一条路。本脚本判定它在真实数据上到底能不能把 resolver_precision 推上去。

隔离设计:训**一个**生成器,只换 resolver。SID recall 因此完全相同(同一 checkpoint),
resolver_precision 的变化**纯粹**来自 resolver 策略 —— 干净的受控对比。

fixture 大多无碰撞,resolver_precision 恒为 1、看不出差异。真实结论必须在 Amazon Beauty 上跑
(把 prepare_amazon(source="fixture") 换成 source="prepared")。这里用小码本人为制造碰撞,
只为演示脚本跑通。

    python scripts/exp_cooccurrence_resolver.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rec.data import build_sequence_dataset, prepare_amazon  # noqa: E402
from hybrid_rec.determinism import set_determinism                  # noqa: E402
from hybrid_rec.evaluation import evaluate                          # noqa: E402
from hybrid_rec.retrieval import GenerativeConfig, GenerativeRetriever  # noqa: E402
from hybrid_rec.sid import RQVAE, SIDResolver, build_cooccurrence   # noqa: E402

K = 10


def main() -> None:
    set_determinism(seed=42)
    prep = prepare_amazon(source="fixture", n_items=400, n_users=250,
                          interactions_per_user=16, dim=32, seed=0)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=5)
    test = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=5)

    # 小码本人为制造碰撞(真实数据不需要,真实数据本就 86% 碰撞)
    cfg = GenerativeConfig(codebook_size=32, n_levels=3, epochs=20, beam_width=10, seed=0)
    rq = RQVAE(in_dim=prep.embeddings.shape[1], latent_dim=16, codebook_size=32, n_levels=3, seed=42)
    rq.fit(prep.embeddings, epochs=30, seed=42)
    sid_codes = rq.assign_ids(prep.embeddings)

    cooc = build_cooccurrence(prep.interactions, prep.split["train"], n_items=prep.n_items, window=5)
    print(f"[data] source={prep.data_source} n_items={prep.n_items} "
          f"test={len(test)} 共现非零元={cooc.nnz}")

    res_pop = SIDResolver(sid_codes, popularity=prep.popularity, strategy="popularity", seed=0)
    res_coo = SIDResolver(sid_codes, popularity=prep.popularity, strategy="cooccurrence",
                          seed=0, cooccurrence=cooc)

    # 训一个生成器,只换 resolver —— SID recall 固定,纯看 resolver 效果
    gen = GenerativeRetriever(sid_codes, res_pop, cfg, constrained=True).fit(train.history, train.target)

    d_pop = gen.diagnose(test.history, test.target, k=K)
    r_pop = evaluate(gen, test, n_items=prep.n_items, data_source=prep.data_source, k=K)
    gen.resolver = res_coo                                  # 只换 resolver
    d_coo = gen.diagnose(test.history, test.target, k=K)
    r_coo = evaluate(gen, test, n_items=prep.n_items, data_source=prep.data_source, k=K)

    print("\n              SID recall   resolver_precision   端到端 Recall@10")
    print(f"popularity    {d_pop['sid_recall_at_k']:.4f}       {d_pop['resolver_precision']:.4f}"
          f"               {r_pop.metrics[f'recall_at_{K}']:.4f}")
    print(f"cooccurrence  {d_coo['sid_recall_at_k']:.4f}       {d_coo['resolver_precision']:.4f}"
          f"               {r_coo.metrics[f'recall_at_{K}']:.4f}")
    print(f"\nSID recall 应相同(同一生成器):{d_pop['sid_recall_at_k']:.4f} vs {d_coo['sid_recall_at_k']:.4f}")
    dp = d_coo["resolver_precision"] - d_pop["resolver_precision"]
    print(f"resolver_precision Δ = {dp:+.4f}  ← 判据:>0 且非精确零才算协同信号真的生效")
    print("\n注:fixture 不承载结论。真实判读需 Amazon Beauty;若 Δ 精确为 0,先查 resolver "
          "是否退化成 popularity(context resolver 的教训)。")


if __name__ == "__main__":
    main()
