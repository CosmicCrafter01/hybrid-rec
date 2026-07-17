"""Retriever 契约 —— 两路召回的共同语言。

契约只有一句话:**输入用户历史(item id 序列),输出 item id 排序列表**。

为什么输出 item 而不是各自的原生表示
------------------------------------
dense 在 item 空间打分,generative 在 SID 空间生成。若契约输出"各自的原生表示",
两路就没有共同的比较对象,融合无从谈起,消融也不可解释 —— 增益到底来自方法还是
来自口径差异,永远说不清。item id 是两路唯一的共同语言。

代价是 generative 必须在内部完成 SID → item 的解析(含碰撞消歧)。这是**正确的归属**:
碰撞是语义 ID 方案的固有成本,不该在评测口径里被藏掉。

哨兵语义
--------
候选不足 k 时,缺位填 `-1`,分数填 `-inf`。

不填真实 item,是因为随便补一个真实 item 会被评测当成一次正经猜测 —— 万一蒙中,
Recall 就凭空多了一分。不重复已有候选,是因为重复会让 top-K 里出现同一个 item 两次,
NDCG 的位置折扣立刻失真。`-inf` 分数则保证补位在后续融合里不会被当成弱正例参与打分。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

# 候选缺位哨兵。与 sid.resolver.UNRESOLVED 一致。
PAD_ITEM = -1


@dataclass
class RetrievalResult:
    """一次召回的产出。

    item_ids : (N, k) int64,每行按分数降序;缺位为 PAD_ITEM(-1)
    scores   : (N, k) float64,与 item_ids 对齐;缺位为 -inf
    diagnostics : 该路自报的观测量(如 generative 的 illegal_sid_rate)。
        **不参与契约**,评测不读它 —— 放在这里是为了让诊断信息有处可去,
        而不是让它悄悄影响排序。
    """

    item_ids: np.ndarray
    scores: np.ndarray
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.item_ids = np.asarray(self.item_ids, dtype=np.int64)
        self.scores = np.asarray(self.scores, dtype=np.float64)
        if self.item_ids.shape != self.scores.shape:
            raise ValueError(
                f"item_ids 与 scores shape 不一致:{self.item_ids.shape} vs {self.scores.shape}"
            )
        if self.item_ids.ndim != 2:
            raise ValueError(f"item_ids 必须为二维 (N, k),实际 ndim={self.item_ids.ndim}")

    @property
    def n_queries(self) -> int:
        return int(self.item_ids.shape[0])

    @property
    def k(self) -> int:
        return int(self.item_ids.shape[1])

    def valid_mask(self) -> np.ndarray:
        """(N, k) bool,标记非哨兵位。"""
        return self.item_ids != PAD_ITEM


def pad_to_k(items: list, scores: list, k: int) -> tuple:
    """把一条候选补齐到 k 位:item 补 PAD_ITEM,分数补 -inf。"""
    n_pad = k - len(items)
    if n_pad <= 0:
        return items[:k], scores[:k]
    return items + [PAD_ITEM] * n_pad, scores + [-np.inf] * n_pad


class Retriever(ABC):
    """召回抽象。两路都实现它,才谈得上比较与融合。"""

    @abstractmethod
    def retrieve(self, histories: np.ndarray, k: int = 10) -> RetrievalResult:
        """对每条历史召回 top-k item。

        参数
        ----------
        histories : (N, history_len) int64,用户历史的 item id 序列
        k : 每条历史返回的候选数

        返回
        ----
        RetrievalResult,其 item_ids 为 (N, k)
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        """该路的名字,写进评测报告用于区分。"""
        raise NotImplementedError
