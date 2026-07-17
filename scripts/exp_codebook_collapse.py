"""码本坍缩修复对照:gradient vs EMA+死码重置。

对比两种 codebook 更新在 **tokenizer 层**的坍缩指标(usage / 唯一 SID 数 / 碰撞率)。
这是第 4 步的核心 A/B —— EMA+死码重置能不能把 usage 抬起来、碰撞率压下去。

**只对比 tokenizer 层**。修码本对下游 generative Recall 的影响(sid_recall 会不会因 SID
变独特而掉、resolver_precision 会不会因碰撞降而升)由 `GenerativeRetriever.diagnose` 在
真实数据 + 训练好 generator 后测 —— 那是把负担从 resolver 转给生成器的关键观测,
别只看 tokenizer 层的 usage 就宣布胜利。

真实数据:把 prepare_amazon(source="fixture") 换成 source="prepared"。

    python scripts/exp_codebook_collapse.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rec.config import load_sid_config                       # noqa: E402
from hybrid_rec.data import prepare_amazon                          # noqa: E402
from hybrid_rec.determinism import set_determinism                  # noqa: E402
from hybrid_rec.sid import RQVAE, SIDResolver                       # noqa: E402


def run(update: str, prep, cfg, reset_dead_every: int = 0) -> dict:
    set_determinism(seed=42)   # 每个配置独立复位,保证两边只差 codebook_update 一个变量
    rq = RQVAE(
        in_dim=prep.embeddings.shape[1], latent_dim=cfg.rqvae["latent_dim"],
        codebook_size=cfg.rqvae["codebook_size"], n_levels=cfg.rqvae["n_levels"],
        hidden=cfg.rqvae["hidden"], commitment=cfg.rqvae["commitment"],
        identity_encoder=cfg.rqvae["identity_encoder"], seed=cfg.rqvae["seed"],
        codebook_update=update,
    ).fit(prep.embeddings, epochs=cfg.rqvae["epochs"], lr=cfg.rqvae["lr"],
          seed=cfg.rqvae["seed"], kmeans_init=cfg.rqvae["kmeans_init"],
          reset_dead_every=reset_dead_every)
    sid = rq.assign_ids(prep.embeddings)
    resolver = SIDResolver(sid, popularity=prep.popularity, strategy="popularity")
    return {
        "usage": [round(u, 4) for u in rq.codebook_usage(sid)],
        "n_unique_sids": resolver.n_unique_sids,
        "collision_rate": round(resolver.collision_rate, 4),
    }


def main() -> None:
    prep = prepare_amazon(source="fixture", n_items=800, n_users=300,
                          interactions_per_user=14, dim=64, seed=0)
    cfg = load_sid_config("sid_a")
    print(f"[data] source={prep.data_source} n_items={prep.n_items} "
          f"codebook_size={cfg.rqvae['codebook_size']} n_levels={cfg.rqvae['n_levels']}")

    grad = run("gradient", prep, cfg)
    ema = run("ema", prep, cfg, reset_dead_every=5)

    print("\n            码本 usage(三级)          唯一SID   碰撞率")
    print(f"gradient    {grad['usage']}   {grad['n_unique_sids']:>6}   {grad['collision_rate']}")
    print(f"ema+reset   {ema['usage']}   {ema['n_unique_sids']:>6}   {ema['collision_rate']}")
    print(f"\n唯一 SID: {grad['n_unique_sids']} → {ema['n_unique_sids']} "
          f"({(ema['n_unique_sids'] / max(grad['n_unique_sids'], 1) - 1) * 100:+.1f}%)")
    print(f"碰撞率: {grad['collision_rate']} → {ema['collision_rate']}")
    print("\n注:fixture 不承载结论。真实判读需 Amazon Beauty;且 tokenizer 层改善后,"
          "\n必须用 diagnose 探针看下游 sid_recall/resolver_precision 各自怎么动(负担转移)。")


if __name__ == "__main__":
    main()
