"""分桶诊断:按 target item 热度桶分组的 Recall。"""
from __future__ import annotations

import math

import numpy as np

from hybrid_rec.evaluation import recall_by_bucket


def test_recall_by_bucket_groups_by_target_bucket():
    # 3 个 item:item0=head(桶0), item1=mid(桶1), item2=tail(桶2)
    item_buckets = np.array([0, 1, 2])
    # 4 个 query:target 分别是 0,0,1,2;命中情况人工构造
    item_ids = np.array([
        [0, 9],   # target 0 命中
        [9, 9],   # target 0 未命中
        [1, 9],   # target 1 命中
        [9, 9],   # target 2 未命中
    ])
    targets = np.array([0, 0, 1, 2])
    r = recall_by_bucket(item_ids, targets, item_buckets, k=2)
    assert r[0] == (0.5, 2)     # head:2 个 query,命中 1
    assert r[1] == (1.0, 1)     # mid:1 个,命中
    assert r[2] == (0.0, 1)     # tail:1 个,未命中


def test_recall_by_bucket_carries_n_for_confidence():
    """带 n 是因为 tail 桶样本可能很少,recall 点估计的可信度要看 n。"""
    item_buckets = np.array([0, 2])
    item_ids = np.array([[0], [1], [1]])
    targets = np.array([0, 1, 1])       # 1 个 head,2 个 tail
    r = recall_by_bucket(item_ids, targets, item_buckets, k=1)
    assert r[0][1] == 1 and r[2][1] == 2


def test_recall_by_bucket_empty():
    assert recall_by_bucket(np.zeros((0, 2)), np.zeros(0), np.array([0]), k=2) == {}


def test_recall_by_bucket_matches_overall():
    """各桶 recall 按 n 加权平均应等于总体 recall(分桶不改变总量,只是分组)。"""
    from hybrid_rec.evaluation import recall_at_k
    rng = np.random.default_rng(0)
    n_items = 20
    item_buckets = rng.integers(0, 3, size=n_items)
    item_ids = rng.integers(0, n_items, size=(50, 5))
    targets = rng.integers(0, n_items, size=50)
    per = recall_by_bucket(item_ids, targets, item_buckets, k=5)
    weighted = sum(r * n for r, n in per.values()) / sum(n for _, n in per.values())
    assert abs(weighted - recall_at_k(item_ids, targets, 5)) < 1e-9
