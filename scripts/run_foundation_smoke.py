"""地基冒烟:在 fixture 上把两路召回各自跑通,产出报告。

这**不是**实验,是控制流验证。fixture 是随机高斯 embedding + 随机交互,
它的 Recall 不承载任何真实结论 —— 报告的 is_reportable 会自己说这件事。

    python scripts/run_foundation_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rec.config import load_sid_config                       # noqa: E402
from hybrid_rec.data import build_sequence_dataset, prepare_amazon  # noqa: E402
from hybrid_rec.evaluation import evaluate                          # noqa: E402
from hybrid_rec.determinism import set_determinism                  # noqa: E402
from hybrid_rec.retrieval import DenseConfig, DenseRetriever, GenerativeRetriever  # noqa: E402
from hybrid_rec.sid import RQVAE, SIDResolver                       # noqa: E402

# 两路必须取同一值,否则一方过滤复购、另一方不过滤,差异里就混进了与方法无关的变量。
EXCLUDE_HISTORY = False
K = 10


def main() -> None:
    # 固定整条管线的随机性(含 CPU 单线程),否则同 seed 也会跑出不同码本,A/B 对照不稳。
    set_determinism(seed=42)

    prep = prepare_amazon(
        source="fixture", n_items=200, n_users=150, interactions_per_user=12, dim=32, seed=0
    )
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=4)
    test = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=4)
    print(f"[data] source={prep.data_source} n_items={prep.n_items} "
          f"train={len(train)} test={len(test)}")

    cfg = load_sid_config("sid_a")
    print(f"[config] {cfg.name} sida_verdict={cfg.sida_verdict}(预判,非结果)")

    rq = RQVAE(
        in_dim=prep.embeddings.shape[1],
        latent_dim=cfg.rqvae["latent_dim"],
        codebook_size=cfg.rqvae["codebook_size"],
        n_levels=cfg.rqvae["n_levels"],
        hidden=cfg.rqvae["hidden"],
        commitment=cfg.rqvae["commitment"],
        identity_encoder=cfg.rqvae["identity_encoder"],
        seed=cfg.rqvae["seed"],   # __init__ 也要 seed,否则参数初始化不确定(见 determinism.py)
    ).fit(
        prep.embeddings,
        epochs=cfg.rqvae["epochs"],
        lr=cfg.rqvae["lr"],
        seed=cfg.rqvae["seed"],
        kmeans_init=cfg.rqvae["kmeans_init"],
    )
    sid_codes = rq.assign_ids(prep.embeddings)
    usage = rq.codebook_usage(sid_codes)
    print(f"[sid] codebook_usage per level = {[round(u, 4) for u in usage]}")

    resolver = SIDResolver(sid_codes, popularity=prep.popularity, strategy="popularity", seed=0)
    print(f"[sid] {resolver}")

    dense = DenseRetriever(
        prep.embeddings, DenseConfig(epochs=10, seed=0), exclude_history=EXCLUDE_HISTORY
    ).fit(train.history, train.target)
    gen = GenerativeRetriever(
        sid_codes, resolver, cfg.generative_config(),
        constrained=True, exclude_history=EXCLUDE_HISTORY,
    ).fit(train.history, train.target)

    print()
    for r in (dense, gen):
        report = evaluate(r, test, n_items=prep.n_items, data_source=prep.data_source, k=K)
        print(report)
        for name, val in sorted(report.diagnostics.items()):
            print(f"    {name} = {val}")

    print(
        "\n以上数字来自 fixture(随机 embedding + 随机交互),is_reportable=False。"
        "\n它只证明控制流通了 —— 不证明任何方法有效。真实结论需 data/cache 的 Amazon Beauty。"
    )


if __name__ == "__main__":
    main()
