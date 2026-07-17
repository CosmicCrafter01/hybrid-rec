"""多路融合 —— 把 dense 与 generative 的召回合成一路。

为什么用 RRF(Reciprocal Rank Fusion),不用加权分数
--------------------------------------------------
两路的分数**尺度不可比**:dense 是内积(连续、有正有负),generative 是 beam 的负 rank
(保序标量,不是概率)。直接加权相加会被尺度主导,谁分数绝对值大谁说了算,毫无意义。

RRF 只用**排名**、不用分数值:fused(item) = Σ_path w_path / (C + rank_path(item))。
排名是无量纲的,两路天然可比。这也是工业界融合多路召回的标准做法。

融合为什么有意义(3a 实测)
--------------------------
融合的增益不来自两路各自的强度,来自**互补命中** —— 一路命中另一路漏掉的 item。
真实数据 3a:generative 有 88 个 dense 漏掉的独占命中,并集命中 0.064 > dense 单路 0.043。
所以融合能超过任一单路,即使 generative 单独弱于 dense。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from hybrid_rec.retrieval.base import PAD_ITEM, RetrievalResult, Retriever, pad_to_k

DEFAULT_RRF_C = 60.0   # RRF 常数,经验默认 60;越大越拉平排名差异


def fuse_rrf(
    results: Sequence[RetrievalResult],
    k: int,
    rrf_c: float = DEFAULT_RRF_C,
    weights: Optional[Sequence[float]] = None,
) -> RetrievalResult:
    """把多路 RetrievalResult 用 RRF 融合成一路 top-k。

    参数
    ----------
    results : 各路召回结果,shape 必须一致(同一批 query)
    k : 融合后每条返回的候选数
    rrf_c : RRF 常数
    weights : 各路权重,默认均等。权重只调**相对**贡献,不涉及分数尺度
    """
    if not results:
        raise ValueError("融合至少需要一路结果")
    n = results[0].n_queries
    for r in results:
        if r.n_queries != n:
            raise ValueError("各路结果的 query 数不一致,无法融合")
    if weights is None:
        weights = [1.0] * len(results)
    if len(weights) != len(results):
        raise ValueError(f"weights 数 {len(weights)} 与路数 {len(results)} 不一致")

    fused_items: List[List[int]] = []
    fused_scores: List[List[float]] = []
    for i in range(n):
        score: Dict[int, float] = defaultdict(float)
        for w, res in zip(weights, results):
            for rank, item in enumerate(res.item_ids[i]):
                it = int(item)
                if it == PAD_ITEM:
                    continue                       # 哨兵不参与融合
                score[it] += w / (rrf_c + rank + 1)   # rank 0-indexed → +1
        # 融合分降序;平票按 item id 升序,保证可复现
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        items = [it for it, _ in ranked]
        scores = [s for _, s in ranked]
        items, scores = pad_to_k(items, scores, k)
        fused_items.append(items)
        fused_scores.append(scores)

    return RetrievalResult(
        item_ids=np.asarray(fused_items, dtype=np.int64),
        scores=np.asarray(fused_scores, dtype=np.float64),
        diagnostics={"fusion": "rrf", "rrf_c": rrf_c, "n_paths": len(results),
                     "weights": list(weights)},
    )


class FusionRetriever(Retriever):
    """把多个 Retriever 融合成一个 Retriever(仍满足契约:进历史、出 item 排序)。

    参数
    ----------
    retrievers : 各路召回器(如 [dense, generative])。必须已训练好
    method : 目前仅 "rrf"
    weights : 各路权重,默认均等
    candidate_depth : 每路先各召回多少个候选进融合池。必须 >= k —— 否则互补命中还没进
        候选池就被截断了,融合白做。默认 max(k, 50)
    rrf_c : RRF 常数

    exclude_history 的一致性由各子召回器自己保证(它们本就必须取同值),融合层不干预。
    """

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        method: str = "rrf",
        weights: Optional[Sequence[float]] = None,
        candidate_depth: Optional[int] = None,
        rrf_c: float = DEFAULT_RRF_C,
    ) -> None:
        if not retrievers:
            raise ValueError("FusionRetriever 至少需要一路召回器")
        if method != "rrf":
            raise ValueError(f"未知融合方法 {method!r},目前仅支持 'rrf'")
        self.retrievers = list(retrievers)
        self.method = method
        self.weights = list(weights) if weights is not None else [1.0] * len(retrievers)
        self.candidate_depth = candidate_depth
        self.rrf_c = float(rrf_c)

    @property
    def name(self) -> str:
        return "fusion_rrf(" + "+".join(r.name for r in self.retrievers) + ")"

    def retrieve(self, histories: np.ndarray, k: int = 10) -> RetrievalResult:
        depth = self.candidate_depth or max(k, 50)
        if depth < k:
            raise ValueError(f"candidate_depth={depth} 小于 k={k},互补命中会被截断")
        results = [r.retrieve(histories, k=depth) for r in self.retrievers]
        fused = fuse_rrf(results, k=k, rrf_c=self.rrf_c, weights=self.weights)
        fused.diagnostics["candidate_depth"] = depth
        fused.diagnostics["paths"] = [r.name for r in self.retrievers]
        return fused
