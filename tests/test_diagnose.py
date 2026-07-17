"""generative 瓶颈拆解(3b)的诊断测试。

用受控的 SID beam(monkeypatch _generate_sids)精确验证 sid_recall / resolver_precision,
不依赖真实训练 —— 诊断的算术必须先是对的,才谈得上在真实数据上判读。
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from hybrid_rec.retrieval import GenerativeConfig, GenerativeRetriever
from hybrid_rec.sid import SIDResolver


def _make_gen(sid_codes, popularity, strategy="popularity"):
    resolver = SIDResolver(sid_codes, popularity=popularity, strategy=strategy, seed=0)
    cfg = GenerativeConfig(codebook_size=8, n_levels=sid_codes.shape[1], beam_width=5, seed=0)
    return GenerativeRetriever(sid_codes, resolver, cfg, constrained=True)


def test_diagnose_decomposition_is_exact():
    """精确拆解:sid_recall / resolver_precision / implied 三个数逐一对上。

    场景:
    - item 0,1,4 各自唯一 SID;item 2,3 共享 SID (2,2),且 item 3 更热;
    - q0 target=0,beam 含 (0,0) → SID 命中,resolver 挑 0(唯一)→ 对;
    - q1 target=1,beam 不含 (1,1) → SID 未命中;
    - q2 target=2,beam 含 (2,2) → SID 命中,但 resolver 按热度挑 3 ≠ 2 → 错。
    """
    sid_codes = np.array([[0, 0], [1, 1], [2, 2], [2, 2], [4, 4]], dtype=np.int64)
    popularity = np.array([1.0, 1.0, 1.0, 9.0, 1.0])   # item 3 最热 → 组 {2,3} 里 resolver 挑 3
    gen = _make_gen(sid_codes, popularity)

    controlled = [
        [(0, 0), (4, 4)],   # q0: 含 target SID (0,0)
        [(4, 4), (0, 0)],   # q1: 不含 target SID (1,1)
        [(2, 2), (4, 4)],   # q2: 含 target SID (2,2)
    ]
    gen._generate_sids = lambda h, beam_width: controlled

    hist = np.zeros((3, 3, 2), dtype=np.int64)          # 内容无关(_generate_sids 被替换)
    targets = np.array([0, 1, 2])
    d = gen.diagnose(hist, targets, k=10)

    assert d["n_sid_hit"] == 2
    assert abs(d["sid_recall_at_k"] - 2 / 3) < 1e-9
    assert abs(d["resolver_precision"] - 1 / 2) < 1e-9      # q0 对、q2 错
    assert abs(d["implied_item_recall"] - 1 / 3) < 1e-9     # 只有 q0 端到端对
    # 自洽恒等式:implied == sid_recall × resolver_precision
    assert abs(d["implied_item_recall"] - d["sid_recall_at_k"] * d["resolver_precision"]) < 1e-9


def test_resolver_precision_is_nan_when_no_sid_hit():
    """SID 全未命中时,resolver_precision 无定义 → NaN 而非 0。

    纪律:'没测到'(无 SID 命中,无从谈 resolver 挑没挑对)不能被读成'挑对率 0'。
    """
    sid_codes = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)
    gen = _make_gen(sid_codes, np.ones(3))
    gen._generate_sids = lambda h, beam_width: [[(2, 2)], [(2, 2)]]   # 都不含各自 target SID

    d = gen.diagnose(np.zeros((2, 2, 2), dtype=np.int64), np.array([0, 1]), k=10)
    assert d["n_sid_hit"] == 0
    assert d["sid_recall_at_k"] == 0.0
    assert math.isnan(d["resolver_precision"])


def test_diagnose_perfect_resolver_implies_sid_recall():
    """无碰撞时 resolver_precision 恒为 1,implied == sid_recall(碰撞代价为零的极限)。"""
    sid_codes = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)   # 全唯一
    gen = _make_gen(sid_codes, np.ones(3))
    gen._generate_sids = lambda h, beam_width: [[(0, 0)], [(5, 5)], [(2, 2)]]  # q1 未命中

    d = gen.diagnose(np.zeros((3, 2, 2), dtype=np.int64), np.array([0, 1, 2]), k=10)
    assert abs(d["sid_recall_at_k"] - 2 / 3) < 1e-9
    assert d["resolver_precision"] == 1.0                   # 无碰撞,命中即挑对
    assert abs(d["implied_item_recall"] - 2 / 3) < 1e-9


def test_diagnose_respects_topk_cutoff():
    """target SID 在 beam 里但排在 k 之外,不算命中 —— 与 retrieve 的 top-k 口径一致。"""
    sid_codes = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)
    gen = _make_gen(sid_codes, np.ones(3))
    # target (0,0) 排在第 3 位,k=2 时被截断
    gen._generate_sids = lambda h, beam_width: [[(1, 1), (2, 2), (0, 0)]]
    d = gen.diagnose(np.zeros((1, 2, 2), dtype=np.int64), np.array([0]), k=2)
    assert d["n_sid_hit"] == 0
    d2 = gen.diagnose(np.zeros((1, 2, 2), dtype=np.int64), np.array([0]), k=3)
    assert d2["n_sid_hit"] == 1


def test_diagnose_rejects_length_mismatch():
    sid_codes = np.array([[0, 0], [1, 1]], dtype=np.int64)
    gen = _make_gen(sid_codes, np.ones(2))
    with pytest.raises(ValueError, match="行数不一致"):
        gen.diagnose(np.zeros((3, 2, 2), dtype=np.int64), np.array([0, 1]), k=5)


def test_retrieve_stays_target_free_diagnose_is_separate():
    """契约纪律:retrieve 永不含 target(线上召回);diagnose 才接受 target(离线分析)。

    这是防 SIDA 那种'为了测量把 target 泄漏进召回路径'的护栏。
    """
    retrieve_params = set(inspect.signature(GenerativeRetriever.retrieve).parameters)
    assert not (retrieve_params & {"target", "targets", "label", "y", "truth", "gold"}), \
        f"retrieve 是契约,永不含 target;当前参数 {retrieve_params}"

    diagnose_params = set(inspect.signature(GenerativeRetriever.diagnose).parameters)
    assert "targets" in diagnose_params, "diagnose 是诊断旁路,应显式接受 target"


def test_diagnose_does_not_mutate_retrieve_behavior():
    """跑过 diagnose 后,retrieve 的产出不变 —— 诊断是旁路,不得有副作用泄漏进召回。"""
    sid_codes = np.array([[0, 0], [1, 1], [2, 2], [2, 2]], dtype=np.int64)
    gen = _make_gen(sid_codes, np.array([1.0, 1.0, 1.0, 5.0]))
    gen._generate_sids = lambda h, beam_width: [[(0, 0), (2, 2)]]
    hist = np.zeros((1, 2, 2), dtype=np.int64)

    before = gen.retrieve(hist, k=3).item_ids.copy()
    gen.diagnose(hist, np.array([0]), k=3)
    after = gen.retrieve(hist, k=3).item_ids
    assert np.array_equal(before, after)
