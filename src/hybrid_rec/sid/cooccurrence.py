"""item-item 协同共现索引 —— 给 resolver 一个**正交于 content** 的消歧信号。

为什么需要它(context resolver 失败之后)
----------------------------------------
碰撞组里的 item,是因为 content embedding 相近才被量化到同一 SID。用 content 相似度在组内
消歧(context resolver)因此注定无效 —— 组内 content 本就无区分(真实数据实测 Δ≈0)。

但"内容相似"不等于"行为相似":内容相近的 a、b,可能被完全不同的用户群购买、跟在完全
不同的 item 后面出现。**协同共现捕捉的正是这个行为信号,与 content 正交**,所以它在
碰撞组内**可能**真有区分度。这是 content 消歧死后,唯一一条"不碰码本、信号正交"的路。

纪律
----
共现矩阵**只从 train 交互统计**(用 test/val 就是时间泄漏)。用户历史是**合法输入**
(用户已知的过去行为),与 target(要预测的答案)有本质区别 —— resolver 用 history 消歧
不违反"不看 target"的协议。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


class CooccurrenceIndex:
    """item-item 共现矩阵 + 归一化打分。

    score(candidate | history) = Σ_{h∈history} C[candidate,h] / sqrt((deg[candidate]+1)(deg[h]+1))

    归一化(除以两端度数的几何均值)是为了**压制热门 item 主导**:否则一个和所有东西都共现
    的热门 item 会在任何历史下都得高分,协同消歧退化成 popularity。
    """

    def __init__(self, matrix: csr_matrix, degree: np.ndarray) -> None:
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"共现矩阵必须为方阵,实际 {matrix.shape}")
        self.C = matrix.tocsr()
        self.deg = np.asarray(degree, dtype=np.float64).ravel()
        self.n_items = int(matrix.shape[0])

    def score(self, candidate: int, history: np.ndarray) -> float:
        """单个候选 item 对一条历史的协同得分。history 里的哨兵(<0)被忽略。"""
        hist = np.asarray(history, dtype=np.int64)
        hist = hist[(hist >= 0) & (hist < self.n_items)]
        if hist.size == 0:
            return 0.0
        cooc = np.asarray(self.C[candidate, hist].todense(), dtype=np.float64).ravel()  # C[cand, h]
        denom = np.sqrt((self.deg[candidate] + 1.0) * (self.deg[hist] + 1.0))
        return float((cooc / denom).sum())

    @property
    def nnz(self) -> int:
        return int(self.C.nnz)

    def __repr__(self) -> str:  # pragma: no cover
        return f"CooccurrenceIndex(n_items={self.n_items}, nnz={self.nnz})"


def build_cooccurrence(
    interactions: np.ndarray,
    split_mask: np.ndarray,
    n_items: int,
    window: int = 5,
) -> CooccurrenceIndex:
    """从 **train** 交互构建窗口共现。

    对每个用户的 train 序列(按时间排序),窗口内(后续 ``window`` 个)的 item 对计一次共现,
    对称累加。窗口(而非全序列)共现更贴近 next-item 的顺序相关性。

    参数
    ----------
    interactions : structured array,含 user_id / item_id / ts
    split_mask : (n_interactions,) bool,标记 train 交互 —— 只用它们,防泄漏
    n_items : catalog 大小(共现矩阵维度)
    window : 共现窗口(序列内后续多少个 item 算共现)
    """
    mask = np.asarray(split_mask, dtype=bool)
    if len(mask) != len(interactions):
        raise ValueError(f"split_mask 长度 {len(mask)} 与 interactions {len(interactions)} 不一致")
    train = interactions[mask]

    by_user: Dict[object, List[int]] = defaultdict(list)
    order = np.argsort(train["ts"], kind="stable")
    for idx in order:
        by_user[train["user_id"][idx].item()].append(int(train["item_id"][idx]))

    rows: List[int] = []
    cols: List[int] = []
    for seq in by_user.values():
        for i in range(len(seq)):
            a = seq[i]
            for j in range(i + 1, min(i + 1 + window, len(seq))):
                b = seq[j]
                if a == b:
                    continue                       # 自共现无意义(复购)
                rows.extend((a, b))                # 对称
                cols.extend((b, a))
    if not rows:
        empty = csr_matrix((n_items, n_items), dtype=np.float64)
        return CooccurrenceIndex(empty, np.zeros(n_items))

    data = np.ones(len(rows), dtype=np.float64)
    C = coo_matrix((data, (rows, cols)), shape=(n_items, n_items)).tocsr()
    C.sum_duplicates()
    degree = np.asarray(C.sum(axis=1)).ravel()
    return CooccurrenceIndex(C, degree)
