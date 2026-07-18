"""召回服务链路 + 监控面板测试。

用假召回器注入,测服务链路的每一环:融合、过滤、去重、兜底、延迟统计 —— 不训练真模型。
"""
from __future__ import annotations

import numpy as np
import pytest

from hybrid_rec.retrieval.base import PAD_ITEM, RetrievalResult, Retriever
from hybrid_rec.service import RecallService, build_dense_index, health_report
from hybrid_rec.service.monitoring import dual_overlap_and_exclusive


class _Fake(Retriever):
    """每行返回同一组 item 的假召回器(忽略 k 的上限,按需补/截)。"""

    def __init__(self, items, name: str) -> None:
        self._items = list(items)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def retrieve(self, histories, k=10):
        n = len(histories)
        row = (self._items + [PAD_ITEM] * k)[:k]
        ids = np.array([row] * n, dtype=np.int64)
        scores = np.tile(np.arange(k, 0, -1, dtype=np.float64), (n, 1))
        return RetrievalResult(item_ids=ids, scores=scores)


# --- DenseIndex -------------------------------------------------------------


def test_dense_index_numpy_search():
    emb = np.eye(4, dtype=np.float32)              # 4 个正交单位向量
    idx = build_dense_index(emb, use_faiss=False)
    scores, ids = idx.search(emb[:2], k=2)
    assert ids[0][0] == 0 and ids[1][0] == 1        # 每个 query 最近的是自己
    assert idx.footprint_bytes() == emb.nbytes
    assert idx.backend == "numpy"


# --- RecallService 链路 -----------------------------------------------------


def _svc(dense_items, gen_items, **kw):
    return RecallService(_Fake(dense_items, "dense"), _Fake(gen_items, "gen"),
                         candidate_depth=10, **kw)


def test_service_fuses_both_paths():
    svc = _svc([1, 2, 3], [4, 5, 6])
    items, m = svc.serve_batch(np.zeros((3, 4), dtype=np.int64), k=4)
    assert items.shape == (3, 4)
    row = set(int(x) for x in items[0] if x != PAD_ITEM)
    assert row & {1, 2, 3} and row & {4, 5, 6}       # 两路都进了结果
    assert m.n_requests == 3 and m.latency_p95_ms >= 0


def test_service_falls_back_when_generative_empty():
    """生成式路全 PAD(吐不出合法结果)→ 兜底只用稠密,fallback_rate 记 1。"""
    svc = _svc([1, 2, 3], [])                        # gen 无结果
    items, m = svc.serve_batch(np.zeros((2, 4), dtype=np.int64), k=3)
    assert m.fallback_rate == 1.0
    row = set(int(x) for x in items[0] if x != PAD_ITEM)
    assert row <= {1, 2, 3}                           # 只剩稠密的


def test_service_blocklist_filtered():
    svc = _svc([1, 2, 3], [4, 5, 6], blocklist={2, 5})
    items, _ = svc.serve_batch(np.zeros((1, 4), dtype=np.int64), k=6)
    assert 2 not in items[0] and 5 not in items[0]


def test_service_excludes_history():
    svc = _svc([1, 2, 3], [4, 5, 6], exclude_history=True)
    hist = np.array([[1, 4, 9, 9]], dtype=np.int64)
    items, _ = svc.serve_batch(hist, k=6)
    assert 1 not in items[0] and 4 not in items[0]   # 历史已购剔除


def test_service_dedupes():
    svc = _svc([1, 1, 2, 2, 3], [1, 3, 3])           # 两路都有重复
    items, _ = svc.serve_batch(np.zeros((1, 4), dtype=np.int64), k=5)
    real = [int(x) for x in items[0] if x != PAD_ITEM]
    assert len(real) == len(set(real)), "结果不得有重复 item"


def test_service_pads_when_insufficient():
    svc = _svc([1, 2], [1, 2])                        # 去重后只有 2 个真实 item
    items, m = svc.serve_batch(np.zeros((1, 4), dtype=np.int64), k=5)
    assert list(items[0][:2]) == [1, 2] or set(items[0][:2]) == {1, 2}
    assert (items[0] == PAD_ITEM).sum() == 3          # 不足补哨兵,不补真实 item
    assert m.empty_rate == 0.0                        # 有 2 个,不算空


def test_service_candidate_depth_must_cover_k():
    svc = _svc([1, 2, 3], [4, 5, 6])
    with pytest.raises(ValueError, match="不足 k"):
        svc.serve_batch(np.zeros((1, 4), dtype=np.int64), k=50)  # k > candidate_depth=10


# --- 监控面板 ---------------------------------------------------------------


def test_dual_overlap_and_exclusive_counts():
    dense = np.array([[10, 1], [2, 3]])
    gen = np.array([[10, 7], [20, 8]])               # q0 都含 10(重合);q1 gen 独有 20
    targets = np.array([10, 20])
    r = dual_overlap_and_exclusive(dense, gen, targets)
    assert r["gen_exclusive_hit_rate"] == 0.5        # q1 gen 命中 dense 漏
    assert r["dense_exclusive_hit_rate"] == 0.0


def test_health_report_aggregates_without_recompute():
    dense = np.array([[1, 2]])
    gen = np.array([[3, 4]])
    rep = health_report(
        dense_ids=dense, gen_ids=gen, targets=np.array([3]),
        illegal_sid_rate=0.0, collision_rate=0.857, codebook_usage=[0.08, 0.15, 0.16],
        empty_recall_rate=0.01, fallback_rate=0.05,
    )
    assert rep.illegal_sid_rate == 0.0
    assert rep.collision_rate == 0.857
    assert rep.gen_exclusive_hit_rate == 1.0          # target 3 只在 gen
    assert rep.fallback_rate == 0.05


def test_health_report_keeps_nan_when_unmeasured():
    """未提供的量保持 NaN,不被填 0 —— '没测'不能读成'没问题'。"""
    import math
    rep = health_report(
        dense_ids=np.array([[1]]), gen_ids=np.array([[2]]), targets=np.array([9]),
        illegal_sid_rate=float("nan"), collision_rate=0.5, codebook_usage=[0.1],
    )
    assert math.isnan(rep.illegal_sid_rate)
    assert math.isnan(rep.empty_recall_rate)          # 默认未提供 → NaN
