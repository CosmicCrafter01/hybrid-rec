"""第 3 步诊断:融合前提(3a) + 生成式瓶颈拆解(3b)。

这两个诊断决定后续所有投入方向,必须在真实数据 + 评全体用户口径下跑才有意义。
本脚本在 fixture 上跑通逻辑;真实结论在有 Amazon Beauty 缓存的机器上跑
(把 prepare_amazon 换成 source="prepared")。

3a 融合前提:项目卖点是融合稠密+生成式。融合有没有增益,取决于两路是否命中不同 item。
  - 若"generative 命中 & dense 漏"占比明显 >0 → 融合有上限空间,值得做;
  - 若两路命中高度重叠、generative 几乎没有独占命中 → 融合前提存疑。

3b 瓶颈拆解:generative 输给 dense,是"没生成对 SID"还是"resolver 挑错 item"?
  - resolver_precision 是主瓶颈 → 主攻码本坍缩 + 上下文 resolver;
  - sid_recall 是主瓶颈 → 才考虑加强生成器(更大模型 / T5)。

    python scripts/diag_retrieval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from hybrid_rec.determinism import set_determinism                  # noqa: E402
from hybrid_rec.config import load_sid_config                       # noqa: E402
from hybrid_rec.data import build_sequence_dataset, prepare_amazon  # noqa: E402
from hybrid_rec.evaluation import evaluate                          # noqa: E402
from hybrid_rec.retrieval import DenseConfig, DenseRetriever, GenerativeRetriever  # noqa: E402
from hybrid_rec.retrieval.base import PAD_ITEM                      # noqa: E402
from hybrid_rec.sid import RQVAE, SIDResolver                       # noqa: E402

EXCLUDE_HISTORY = False
K = 10


def fusion_overlap(dense_ids: np.ndarray, gen_ids: np.ndarray, targets: np.ndarray) -> dict:
    """3a:两路 top-k 的重叠与互补命中。"""
    n = len(targets)
    jaccard_sum = 0.0
    both_hit = dense_only = gen_only = neither = 0
    for i in range(n):
        d = set(int(x) for x in dense_ids[i] if x != PAD_ITEM)
        g = set(int(x) for x in gen_ids[i] if x != PAD_ITEM)
        union = d | g
        jaccard_sum += (len(d & g) / len(union)) if union else 0.0
        t = int(targets[i])
        dh, gh = t in d, t in g
        if dh and gh:
            both_hit += 1
        elif dh:
            dense_only += 1
        elif gh:
            gen_only += 1
        else:
            neither += 1
    return {
        "mean_jaccard": jaccard_sum / n if n else float("nan"),
        "both_hit": both_hit,
        "dense_only_hit": dense_only,
        "gen_only_hit": gen_only,          # ← generative 命中且 dense 漏 = 融合的净增益来源
        "neither_hit": neither,
        "gen_complementary_rate": gen_only / n if n else float("nan"),
        "n_queries": n,
    }


def main() -> None:
    set_determinism(seed=42)

    # 真实数据:改成 prepare_amazon(source="prepared", cache_dir="data/cache/amazon_beauty")
    prep = prepare_amazon(source="fixture", n_items=300, n_users=200,
                          interactions_per_user=14, dim=32, seed=0)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=4)
    test = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=4)
    print(f"[data] source={prep.data_source} n_items={prep.n_items} "
          f"train={len(train)} test={len(test)}")

    cfg = load_sid_config("sid_a")
    rq = RQVAE(
        in_dim=prep.embeddings.shape[1], latent_dim=cfg.rqvae["latent_dim"],
        codebook_size=cfg.rqvae["codebook_size"], n_levels=cfg.rqvae["n_levels"],
        hidden=cfg.rqvae["hidden"], commitment=cfg.rqvae["commitment"],
        identity_encoder=cfg.rqvae["identity_encoder"], seed=cfg.rqvae["seed"],
    ).fit(prep.embeddings, epochs=cfg.rqvae["epochs"], lr=cfg.rqvae["lr"],
          seed=cfg.rqvae["seed"], kmeans_init=cfg.rqvae["kmeans_init"])
    sid_codes = rq.assign_ids(prep.embeddings)
    resolver = SIDResolver(sid_codes, popularity=prep.popularity, strategy="popularity", seed=0)

    dense = DenseRetriever(prep.embeddings, DenseConfig(epochs=10, seed=0),
                           exclude_history=EXCLUDE_HISTORY).fit(train.history, train.target)
    gen = GenerativeRetriever(sid_codes, resolver, cfg.generative_config(),
                              constrained=True, exclude_history=EXCLUDE_HISTORY).fit(
        train.history, train.target)

    r_dense = evaluate(dense, test, n_items=prep.n_items, data_source=prep.data_source, k=K)
    r_gen = evaluate(gen, test, n_items=prep.n_items, data_source=prep.data_source, k=K)
    print(f"\n[baseline] {r_dense}")
    print(f"[baseline] {r_gen}")

    # --- 3a 融合前提 ---
    dense_ids = dense.retrieve(test.history, k=K).item_ids
    gen_ids = gen.retrieve(test.history, k=K).item_ids
    ov = fusion_overlap(dense_ids, gen_ids, test.target)
    print("\n=== 3a 融合前提 ===")
    print(f"  两路 top-{K} 平均 Jaccard 重叠: {ov['mean_jaccard']:.4f}")
    print(f"  四象限: 都中={ov['both_hit']} 仅dense={ov['dense_only_hit']} "
          f"仅gen={ov['gen_only_hit']} 都漏={ov['neither_hit']}")
    print(f"  generative 独占命中率(融合净增益来源): {ov['gen_complementary_rate']:.4f}")
    print("  判读: 独占命中率明显>0 → 融合有上限空间;≈0 → 融合前提存疑")

    # --- 3b 生成式瓶颈拆解 ---
    d = gen.diagnose(test.history, test.target, k=K)
    print("\n=== 3b 生成式瓶颈拆解 ===")
    print(f"  sid_recall@{K}(生成器有没有生成对 SID): {d['sid_recall_at_k']:.4f}")
    print(f"  resolver_precision(SID 命中时挑对 item 的条件率): {d['resolver_precision']:.4f}")
    print(f"  implied_item_recall = 二者乘积: {d['implied_item_recall']:.4f}")
    print(f"  实际 gen Recall@{K}(自洽校验,应 ≈ implied): {r_gen.metrics[f'recall_at_{K}']:.4f}")
    print(f"  SID 命中 query: {d['n_sid_hit']}/{d['n_queries']}")
    print("  判读: resolver_precision 低是主因 → 主攻码本坍缩+上下文resolver;"
          "sid_recall 低是主因 → 才考虑加强生成器")

    print("\n注:以上为 fixture,不承载结论。真实判读需在 Amazon Beauty + 评全体用户口径下跑。")


if __name__ == "__main__":
    main()
