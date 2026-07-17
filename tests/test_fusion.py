"""RRF 融合 —— 把 dense 与 generative 合成一路,靠互补命中超过任一单路。"""
from __future__ import annotations

import numpy as np
import pytest

from hybrid_rec.evaluation import recall_at_k
from hybrid_rec.retrieval import FusionRetriever, fuse_rrf
from hybrid_rec.retrieval.base import PAD_ITEM, RetrievalResult, Retriever


def _result(item_ids):
    ids = np.asarray(item_ids, dtype=np.int64)
    scores = np.tile(np.arange(ids.shape[1], 0, -1, dtype=np.float64), (ids.shape[0], 1))
    return RetrievalResult(item_ids=ids, scores=scores)


class _Fake(Retriever):
    """固定返回预设结果的假召回器(忽略 k),用于结构测试。"""

    def __init__(self, result: RetrievalResult, name: str) -> None:
        self._r = result
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def retrieve(self, histories, k=10):
        return self._r


# --- 灵魂测试:互补命中 -----------------------------------------------------


def test_fusion_recovers_complementary_hits():
    """dense 命中 q0、漏 q1;gen 命中 q1、漏 q0 → 融合把两个都捞进 top-k,recall 超过单路。

    这是融合存在的全部理由:增益来自互补命中,不来自单路强度。
    """
    dense = _result([[10, 1], [2, 3], [4, 5]])      # q0 有 target 10
    gen = _result([[6, 7], [20, 8], [9, 0]])        # q1 有 target 20
    targets = np.array([10, 20, 99])

    fused = fuse_rrf([dense, gen], k=2)
    assert recall_at_k(fused.item_ids, targets, 2) == pytest.approx(2 / 3)   # q0,q1 都中
    assert recall_at_k(dense.item_ids, targets, 2) == pytest.approx(1 / 3)   # 单路各只中 1
    assert recall_at_k(gen.item_ids, targets, 2) == pytest.approx(1 / 3)


# --- RRF 打分 ---------------------------------------------------------------


def test_rrf_prefers_item_ranked_high_in_both():
    """两路都排在前面的 item,融合分最高。"""
    a = _result([[5, 1, 2]])
    b = _result([[5, 3, 4]])
    fused = fuse_rrf([a, b], k=3)
    assert fused.item_ids[0][0] == 5                # 5 在两路都 rank0


def test_rrf_skips_pad_sentinel():
    a = RetrievalResult(item_ids=np.array([[1, PAD_ITEM]]), scores=np.array([[0.9, -np.inf]]))
    b = _result([[1, 2]])
    fused = fuse_rrf([a, b], k=3)
    row = [int(x) for x in fused.item_ids[0] if x != PAD_ITEM]
    assert 1 in row and PAD_ITEM not in row[:2]


def test_rrf_weights_shift_ranking():
    a = _result([[1, 9]])
    b = _result([[2, 9]])
    fused = fuse_rrf([a, b], k=3, weights=[10.0, 1.0])   # 偏向 a
    order = list(fused.item_ids[0])
    assert order.index(1) < order.index(2), "加大 a 的权重,item1 应排在 item2 前"


def test_rrf_is_reproducible_on_ties():
    a = _result([[1, 2, 3]])
    b = _result([[3, 2, 1]])
    f1 = fuse_rrf([a, b], k=3)
    f2 = fuse_rrf([a, b], k=3)
    assert np.array_equal(f1.item_ids, f2.item_ids)


def test_fuse_rejects_mismatched_shapes():
    a = _result([[1, 2], [3, 4]])
    b = _result([[1, 2]])
    with pytest.raises(ValueError, match="query 数不一致"):
        fuse_rrf([a, b], k=2)


# --- FusionRetriever 契约 ---------------------------------------------------


def test_fusion_retriever_satisfies_contract():
    r = _result([[1, 2, 3], [4, 5, 6]])
    fr = FusionRetriever([_Fake(r, "dense"), _Fake(r, "gen")], candidate_depth=3)
    out = fr.retrieve(np.zeros((2, 4), dtype=np.int64), k=2)
    assert out.item_ids.shape == (2, 2)
    assert out.item_ids.dtype == np.int64
    assert "fusion" in fr.name and "dense" in fr.name and "gen" in fr.name


def test_candidate_depth_must_cover_k():
    """每路召回深度必须 >= k,否则互补命中还没进候选池就被截断。"""
    r = _result([[1, 2, 3]])
    fr = FusionRetriever([_Fake(r, "a")], candidate_depth=3)
    with pytest.raises(ValueError, match="截断"):
        fr.retrieve(np.zeros((1, 2), dtype=np.int64), k=10)


def test_fusion_output_carries_diagnostics():
    r = _result([[1, 2, 3], [4, 5, 6]])
    fr = FusionRetriever([_Fake(r, "dense"), _Fake(r, "gen")], candidate_depth=3)
    out = fr.retrieve(np.zeros((2, 4), dtype=np.int64), k=2)
    assert out.diagnostics["fusion"] == "rrf"
    assert out.diagnostics["paths"] == ["dense", "gen"]
