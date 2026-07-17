"""Recall@K / NDCG@K。

单正例下的等价关系(必须写明,否则日后会误以为报了两个独立信号)
------------------------------------------------------------
本项目是 next-item 场景:每条样本**只有一个**正例。此时

- Recall@K ≡ HitRate@K:正例在 top-K 内即贡献 1.0,否则 0.0;
- NDCG@K 退化为 `1/log2(rank+2)`(rank 为 0-indexed 命中位置),因为 IDCG 恒为 1。

所以两者携带的信息高度重叠:Recall 只问"中没中",NDCG 额外问"中在多靠前"。
它们**不是**两个独立证据 —— 若某个改动让 Recall 与 NDCG 同向变化,那是同一件事的
两种说法,不能当成两条互相印证的证据来报。
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from hybrid_rec.retrieval.base import PAD_ITEM


def _hit_ranks(item_ids: np.ndarray, targets: np.ndarray, k: int) -> np.ndarray:
    """每条样本正例的命中位置(0-indexed);未命中为 -1。

    哨兵位(PAD_ITEM)不得计为命中 —— 否则 target 恰为 -1 时会假命中。
    真实 item id 非负,所以这个防线在当前数据下是冗余的;保留它是因为
    "冗余的防线"和"不存在的防线"在代码演进里是两回事。
    """
    ids = np.asarray(item_ids, dtype=np.int64)[:, :k]
    tgt = np.asarray(targets, dtype=np.int64).reshape(-1, 1)
    match = (ids == tgt) & (ids != PAD_ITEM)
    hit_any = match.any(axis=1)
    ranks = np.full(ids.shape[0], -1, dtype=np.int64)
    ranks[hit_any] = match.argmax(axis=1)[hit_any]
    return ranks


def recall_at_k(item_ids: np.ndarray, targets: np.ndarray, k: int) -> float:
    """单正例下等价于 HitRate@K。"""
    if len(targets) == 0:
        return float("nan")
    return float((_hit_ranks(item_ids, targets, k) >= 0).mean())


def ndcg_at_k(item_ids: np.ndarray, targets: np.ndarray, k: int) -> float:
    """单正例下 IDCG=1,故 NDCG = 1/log2(rank+2)。"""
    if len(targets) == 0:
        return float("nan")
    ranks = _hit_ranks(item_ids, targets, k)
    # 只在命中位上算折扣。未命中的 rank=-1 会让 log2(rank+2)=0 → 除零;
    # np.where 虽会把 inf 丢掉,但那是"先算错再选对的",别让它留在这儿。
    gains = np.zeros(ranks.shape[0], dtype=np.float64)
    hit = ranks >= 0
    gains[hit] = 1.0 / np.log2(ranks[hit] + 2.0)
    return float(gains.mean())


def compute_metrics(item_ids: np.ndarray, targets: np.ndarray, k: int) -> Dict[str, float]:
    return {
        f"recall_at_{k}": recall_at_k(item_ids, targets, k),
        f"ndcg_at_{k}": ndcg_at_k(item_ids, targets, k),
    }
