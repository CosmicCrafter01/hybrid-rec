"""双路召回服务 —— 把两路模型包成一个线上召回链路。

模型 ≠ 系统。前面所有工作产出的是"两路召回器 + 融合",这里把它们组装成一条真实召回链路:

    双路检索 → 不可推荐过滤 → 去重 → RRF 融合 → 生成式无合法结果时稠密兜底 → 截断返回

并**逐请求测延迟**,产出 p50/p95/p99、QPS、索引内存 —— 这些"线上服务指标"比单一 Recall
更能反映一个召回系统能不能上线。

诚实边界
--------
延迟数字**依赖硬件与数据规模**,CPU/fixture 上的绝对值不承载结论;这里保证的是**测量机制
正确**(单请求计时、分位统计、兜底计数)。真实延迟画像需在目标硬件 + Amazon Beauty 上跑。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from hybrid_rec.retrieval.base import PAD_ITEM, Retriever
from hybrid_rec.retrieval.fusion import DEFAULT_RRF_C, fuse_rrf


@dataclass
class ServiceMetrics:
    """一次批量服务的线上指标。延迟单位 ms。"""

    n_requests: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    qps: float
    fallback_rate: float          # 生成式路无合法结果、触发稠密兜底的请求占比
    empty_rate: float             # 过滤后仍凑不满候选、返回不足 k 的请求占比
    index_footprint_mb: float     # 稠密索引 + SID 结构的内存占用
    backend: str = "unknown"

    def to_dict(self) -> Dict[str, float]:
        d = {k: getattr(self, k) for k in (
            "n_requests", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
            "qps", "fallback_rate", "empty_rate", "index_footprint_mb")}
        d["backend"] = self.backend
        return d

    def __repr__(self) -> str:  # pragma: no cover
        return (f"ServiceMetrics(n={self.n_requests}, p50={self.latency_p50_ms:.2f}ms, "
                f"p95={self.latency_p95_ms:.2f}ms, p99={self.latency_p99_ms:.2f}ms, "
                f"qps={self.qps:.1f}, fallback={self.fallback_rate:.3f}, empty={self.empty_rate:.3f})")


@dataclass
class RecallService:
    """双路召回服务。

    dense / generative 为已训练好的 Retriever。generative 无合法结果时用 dense 兜底 ——
    这是线上必须有的降级:生成式路可能对新用户/稀有历史吐不出合法 SID,系统不能因此返回空。

    参数
    ----------
    candidate_depth : 每路先各召回多少进融合池(必须 >= 返回 k)
    weights : RRF 各路权重 [dense, generative]
    blocklist : 全局不可推荐 item(下架/违规等),任何请求都不返回
    exclude_history : 是否从候选剔除用户历史已购(须与训练/评测口径一致)
    """

    dense: Retriever
    generative: Retriever
    candidate_depth: int = 100
    weights: Sequence[float] = (1.0, 1.0)
    rrf_c: float = DEFAULT_RRF_C
    blocklist: Optional[Set[int]] = None
    exclude_history: bool = False
    index_footprint_mb: float = 0.0
    _blocked: Set[int] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self._blocked = set(int(x) for x in (self.blocklist or set()))

    def _serve_one(self, history: np.ndarray, k: int) -> tuple:
        """单请求召回,返回 (item_ids[k], fallback: bool, is_empty: bool)。"""
        h = np.asarray(history, dtype=np.int64).reshape(1, -1)
        d = self.dense.retrieve(h, k=self.candidate_depth)
        g = self.generative.retrieve(h, k=self.candidate_depth)

        g_valid = [int(x) for x in g.item_ids[0] if x != PAD_ITEM]
        fallback = len(g_valid) == 0
        results = [d] if fallback else [d, g]                 # 生成式无合法结果 → 只用稠密
        wts = [self.weights[0]] if fallback else list(self.weights)

        # 多取一些以便过滤后仍够 k(阻断表 + 历史剔除会吃掉候选)
        blocked = set(self._blocked)
        if self.exclude_history:
            blocked |= set(int(x) for x in history if x != PAD_ITEM)
        fused = fuse_rrf(results, k=self.candidate_depth, rrf_c=self.rrf_c, weights=wts)

        out: List[int] = []
        seen: Set[int] = set()
        for it in fused.item_ids[0]:
            it = int(it)
            if it == PAD_ITEM or it in blocked or it in seen:
                continue                                       # 哨兵 / 阻断 / 去重
            out.append(it)
            seen.add(it)
            if len(out) >= k:
                break
        is_empty = len(out) == 0
        while len(out) < k:
            out.append(PAD_ITEM)                              # 不足补哨兵,不补真实 item
        return out, fallback, is_empty

    def serve_batch(self, histories: np.ndarray, k: int = 10) -> tuple:
        """逐请求服务一批历史,返回 (item_ids[N,k], ServiceMetrics)。

        逐请求(而非向量化)是为了拿到**单请求延迟分布** —— 线上关心的是每个请求多久,
        不是一批的平均。
        """
        if self.candidate_depth < k:
            raise ValueError(f"candidate_depth={self.candidate_depth} < k={k},过滤后可能不足 k")
        hists = np.asarray(histories, dtype=np.int64)
        n = hists.shape[0]
        items: List[List[int]] = []
        latencies: List[float] = []
        n_fallback = 0
        n_empty = 0
        for i in range(n):
            t0 = time.perf_counter()
            row, fb, empty = self._serve_one(hists[i], k)
            latencies.append((time.perf_counter() - t0) * 1000.0)   # ms
            items.append(row)
            n_fallback += int(fb)
            n_empty += int(empty)

        lat = np.asarray(latencies, dtype=np.float64)
        total_s = float(lat.sum()) / 1000.0
        metrics = ServiceMetrics(
            n_requests=n,
            latency_p50_ms=float(np.percentile(lat, 50)) if n else float("nan"),
            latency_p95_ms=float(np.percentile(lat, 95)) if n else float("nan"),
            latency_p99_ms=float(np.percentile(lat, 99)) if n else float("nan"),
            qps=float(n / total_s) if total_s > 0 else float("nan"),
            fallback_rate=n_fallback / n if n else float("nan"),
            empty_rate=n_empty / n if n else float("nan"),
            index_footprint_mb=float(self.index_footprint_mb),
            backend=f"{self.dense.name}+{self.generative.name}",
        )
        return np.asarray(items, dtype=np.int64), metrics
