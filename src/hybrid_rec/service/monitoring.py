"""召回链路健康监控 —— 把散落各处的诊断量聚合成一张可上线监控的面板。

这些指标大半项目里已在算(非法 SID 率、碰撞率、码本利用率、双路重合率、独占命中率),
散在 diagnostics/resolver/rqvae 里。线上系统需要它们**汇成一处、定阈值、报警**。本模块做这件事,
外加补齐纯服务侧的空召回率、兜底触发率。

每个指标配一个"异常时该怎么办",让面板不只是数字,而是"坏了往哪修":
- 非法 SID 率 > 0 → trie 约束失效,检查目录构建;
- 空召回率高 → 兜底没兜住,检查稠密路;
- 碰撞率高 → 码本坍缩,是天花板不是 bug(见诊断);
- 兜底触发率高 → 生成式路对该流量吐不出合法 SID,检查 SID 覆盖。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from hybrid_rec.retrieval.base import PAD_ITEM


@dataclass
class RecallHealthReport:
    """一次评估/一段流量的召回链路健康快照。无法测量的项为 NaN,不填 0。"""

    illegal_sid_rate: float          # 生成式候选中非法 SID 占比(trie 约束下应为 0)
    collision_rate: float            # 落在碰撞组的 item 占比(码本坍缩的直接信号)
    codebook_usage: List[float]      # 各级码本利用率
    dual_overlap_jaccard: float      # 两路 top-k 平均 Jaccard(信号同源度)
    gen_exclusive_hit_rate: float    # 生成式命中且稠密漏(融合净增益来源)
    dense_exclusive_hit_rate: float  # 稠密命中且生成式漏
    empty_recall_rate: float         # 最终返回不足 k 的请求占比
    fallback_rate: float             # 触发稠密兜底的请求占比
    n_queries: int

    def to_dict(self) -> Dict:
        return asdict(self)

    def __repr__(self) -> str:  # pragma: no cover
        return (f"RecallHealthReport(illegal={self.illegal_sid_rate:.4f}, "
                f"collision={self.collision_rate:.4f}, overlap={self.dual_overlap_jaccard:.4f}, "
                f"gen_excl={self.gen_exclusive_hit_rate:.4f}, empty={self.empty_recall_rate:.4f}, "
                f"fallback={self.fallback_rate:.4f})")


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa = set(int(x) for x in a if x != PAD_ITEM)
    sb = set(int(x) for x in b if x != PAD_ITEM)
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def dual_overlap_and_exclusive(
    dense_ids: np.ndarray, gen_ids: np.ndarray, targets: np.ndarray
) -> Dict[str, float]:
    """双路重合(Jaccard)与独占命中率。独占命中是融合价值的度量:gen 命中 dense 漏的越多,
    融合空间越大(3a 的口径)。"""
    n = len(targets)
    if n == 0:
        return {"dual_overlap_jaccard": float("nan"),
                "gen_exclusive_hit_rate": float("nan"),
                "dense_exclusive_hit_rate": float("nan")}
    jac = 0.0
    gen_only = dense_only = 0
    for i in range(n):
        jac += _jaccard(dense_ids[i], gen_ids[i])
        t = int(targets[i])
        dh = t in set(int(x) for x in dense_ids[i] if x != PAD_ITEM)
        gh = t in set(int(x) for x in gen_ids[i] if x != PAD_ITEM)
        if gh and not dh:
            gen_only += 1
        elif dh and not gh:
            dense_only += 1
    return {
        "dual_overlap_jaccard": jac / n,
        "gen_exclusive_hit_rate": gen_only / n,
        "dense_exclusive_hit_rate": dense_only / n,
    }


def health_report(
    *,
    dense_ids: np.ndarray,
    gen_ids: np.ndarray,
    targets: np.ndarray,
    illegal_sid_rate: float,
    collision_rate: float,
    codebook_usage: List[float],
    empty_recall_rate: float = float("nan"),
    fallback_rate: float = float("nan"),
) -> RecallHealthReport:
    """把各来源的诊断量汇成一张健康面板。

    illegal_sid_rate / codebook_usage 来自 generative.diagnostics 与 rqvae;collision_rate
    来自 resolver;empty/fallback 来自 RecallService.serve_batch。汇总处只做聚合,不重算 ——
    避免同名指标在两处用不同口径算出两个值(SIDA 踩过的坑)。
    """
    ov = dual_overlap_and_exclusive(dense_ids, gen_ids, targets)
    return RecallHealthReport(
        illegal_sid_rate=float(illegal_sid_rate),
        collision_rate=float(collision_rate),
        codebook_usage=[float(u) for u in codebook_usage],
        dual_overlap_jaccard=ov["dual_overlap_jaccard"],
        gen_exclusive_hit_rate=ov["gen_exclusive_hit_rate"],
        dense_exclusive_hit_rate=ov["dense_exclusive_hit_rate"],
        empty_recall_rate=float(empty_recall_rate),
        fallback_rate=float(fallback_rate),
        n_queries=int(len(targets)),
    )
