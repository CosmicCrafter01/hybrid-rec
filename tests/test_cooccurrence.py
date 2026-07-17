"""协同共现 resolver —— content 消歧失败后,唯一"信号正交、不碰码本"的一条路。

灵魂测试:证明协同 resolver **真的会挑出不同于 popularity 的 item**。context resolver 在
真实数据上 Δ 精确为 0(疑似退化成 popularity),这里用测试锁死"协同信号确实改变了选择",
否则这条路和 context 一样是自欺。
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from hybrid_rec.sid import CooccurrenceIndex, SIDResolver, build_cooccurrence
from hybrid_rec.sid.resolver import UNRESOLVED


def _interactions(rows):
    dtype = [("user_id", "U64"), ("item_id", "i8"), ("ts", "i8")]
    arr = np.array(rows, dtype=dtype)
    return arr[np.argsort(arr["ts"], kind="stable")]


# --- 共现构建 ---------------------------------------------------------------


def test_build_cooccurrence_is_symmetric_and_windowed():
    # 用户 A: 0→1→2(按 ts)。窗口=5 内两两共现
    inter = _interactions([("A", 0, 1), ("A", 1, 2), ("A", 2, 3)])
    idx = build_cooccurrence(inter, np.ones(3, bool), n_items=3, window=5)
    assert idx.C[0, 1] == idx.C[1, 0] == 1     # 对称
    assert idx.C[0, 2] == 1 and idx.C[1, 2] == 1
    assert idx.C[0, 0] == 0                     # 无自共现


def test_build_cooccurrence_only_uses_train():
    # A 的 0-1 在 train,B 的 2-3 在 val;共现只应含 train 的
    inter = _interactions([("A", 0, 1), ("A", 1, 2), ("B", 2, 3), ("B", 3, 4)])
    mask = np.array([True, True, False, False])
    idx = build_cooccurrence(inter, mask, n_items=4, window=5)
    assert idx.C[0, 1] == 1
    assert idx.C[2, 3] == 0, "val 交互不得进共现矩阵(否则时间泄漏)"


def test_build_cooccurrence_respects_window():
    # 序列 0→1→2→3,窗口=1 只算相邻对
    inter = _interactions([("A", 0, 1), ("A", 1, 2), ("A", 2, 3), ("A", 3, 4)])
    idx = build_cooccurrence(inter, np.ones(4, bool), n_items=4, window=1)
    assert idx.C[0, 1] == 1 and idx.C[1, 2] == 1
    assert idx.C[0, 2] == 0, "窗口=1 时 0 和 2 不相邻,不应共现"


# --- 灵魂测试:协同 ≠ popularity -------------------------------------------


def test_cooccurrence_picks_behavioral_over_popular():
    """碰撞组 {热门 a, 冷门 b};历史与 b 强共现、与 a 无共现 → 协同选 b,popularity 选 a。

    这是整条路成立的关键:证明协同信号**确实改变了选择**,没有退化成 popularity
    (context resolver 真实数据 Δ=0 疑似就是退化了)。
    """
    # item 0=a(热), 1=b(冷) 共享 SID [0,0];item 5 是历史 item
    sid_codes = np.array([[0, 0], [0, 0], [9, 9], [9, 9], [9, 9], [5, 5]], dtype=np.int64)
    popularity = np.array([100.0, 1.0, 1, 1, 1, 1])       # a 远比 b 热

    # 手动共现:b(1) 与历史 5 强共现,a(0) 与 5 无共现
    C = np.zeros((6, 6))
    C[1, 5] = C[5, 1] = 8.0
    cooc = CooccurrenceIndex(csr_matrix(C), np.asarray(C.sum(1)).ravel())

    pop_res = SIDResolver(sid_codes, popularity=popularity, strategy="popularity")
    coo_res = SIDResolver(sid_codes, popularity=popularity, strategy="cooccurrence", cooccurrence=cooc)

    assert pop_res.resolve((0, 0)) == 0                    # popularity 选热门 a
    assert coo_res.resolve((0, 0), history=[5]) == 1, \
        "协同 resolver 未挑出行为相关的 b —— 退化成 popularity 了,这条路就白走"


def test_cooccurrence_normalization_suppresses_hub():
    """归一化压制热门 hub:和一堆东西共现的 hub,不该仅因原始共现次数多就总被选。"""
    # 组 {0=hub, 1=niche},历史=2,另有 3、4 是 hub 的共现伙伴(把 hub 的 degree 撑高)。
    # hub 与历史共现 3 次(但 degree 极高);niche 与历史共现 2 次(且 degree 低)。
    # 未归一化:hub(3) > niche(2);归一化后 hub 被自身高 degree 惩罚 → 选 niche。
    sid_codes = np.array([[0, 0], [0, 0], [7, 7], [8, 8], [9, 9]], dtype=np.int64)
    C = np.zeros((5, 5))
    C[0, 2] = C[2, 0] = 3.0        # hub-历史
    C[0, 3] = C[3, 0] = 50.0       # hub 和 3、4 大量共现 → hub degree 高
    C[0, 4] = C[4, 0] = 50.0
    C[1, 2] = C[2, 1] = 2.0        # niche 只和历史相关 → degree 低
    cooc = CooccurrenceIndex(csr_matrix(C), np.asarray(C.sum(1)).ravel())
    res = SIDResolver(sid_codes, popularity=np.ones(5),
                      strategy="cooccurrence", cooccurrence=cooc)
    assert res.resolve((0, 0), history=[2]) == 1


# --- 回退与纪律 -------------------------------------------------------------


def test_cooccurrence_falls_back_to_popularity_without_signal():
    """无历史 / 历史无协同信号时,回退 popularity(组内最热)。"""
    sid_codes = np.array([[0, 0], [0, 0]], dtype=np.int64)
    cooc = CooccurrenceIndex(csr_matrix(np.zeros((2, 2))), np.zeros(2))
    res = SIDResolver(sid_codes, popularity=np.array([1.0, 9.0]),
                      strategy="cooccurrence", cooccurrence=cooc)
    assert res.resolve((0, 0), history=None) == 1          # 无历史 → 最热
    assert res.resolve((0, 0), history=[]) == 1            # 空历史 → 最热
    assert res.resolve((0, 0), history=[0, 1]) == 1        # 无共现信号 → 最热


def test_resolve_accepts_history_never_target():
    """契约纪律:resolve 可接受 history(合法输入),但签名永远没有 target。"""
    params = set(inspect.signature(SIDResolver.resolve).parameters)
    assert "history" in params, "cooccurrence 需要 history"
    assert not (params & {"target", "label", "y", "truth", "gold"}), \
        f"resolve 永远不含 target,当前参数:{params}"


def test_cooccurrence_requires_index_and_popularity():
    sid_codes = np.array([[0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="必须提供 cooccurrence"):
        SIDResolver(sid_codes, popularity=np.array([1.0]), strategy="cooccurrence")
    cooc = CooccurrenceIndex(csr_matrix(np.zeros((1, 1))), np.zeros(1))
    with pytest.raises(ValueError, match="必须提供 popularity"):
        SIDResolver(sid_codes, strategy="cooccurrence", cooccurrence=cooc)


def test_cooccurrence_reproducible():
    sid_codes = np.array([[0, 0], [0, 0], [1, 1]], dtype=np.int64)
    C = np.zeros((3, 3)); C[1, 2] = C[2, 1] = 4.0
    cooc = CooccurrenceIndex(csr_matrix(C), np.asarray(C.sum(1)).ravel())
    res = SIDResolver(sid_codes, popularity=np.array([5.0, 1, 1]),
                      strategy="cooccurrence", cooccurrence=cooc)
    a = [res.resolve((0, 0), history=[2]) for _ in range(20)]
    assert len(set(a)) == 1                                # 确定,无随机
