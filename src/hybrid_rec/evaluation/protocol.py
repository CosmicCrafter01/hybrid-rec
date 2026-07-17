"""全库评测协议 —— 两路共用的那把尺子。

为什么不提供采样负例入口
------------------------
经典做法是"1 正例 + 99 采样负例里排名",它会把 Recall@10 系统性抬高一个量级以上,
且抬高幅度依赖 catalog 大小与采样分布。本项目后续要做 head/mid/tail 分桶与双路融合,
两者都会改变有效候选分布 —— 采样近似下这些对比全部失真。

所以这里**在协议层面**不提供该参数,而不是提供了再运行期告警。一个不存在的参数
才是真的不会被误用。

为什么报告要自述来路
--------------------
SIDA 的教训:不同解码协议的 Recall 曾被混在同一张相关性表里,把协议缺陷读成了容量结论。
数字必须能自证 protocol 与 data_source,否则"这个 0.04 是怎么来的"半年后没人答得上。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from hybrid_rec.data.sequences import SequenceDataset
from hybrid_rec.evaluation.metrics import compute_metrics
from hybrid_rec.retrieval.base import Retriever

PROTOCOL_FULL_CATALOG = "full_catalog"


@dataclass
class EvalReport:
    """一次评测的完整产出,自述其来路。

    data_source 为 "fixture" 时,该报告的数字**不得**用于任何对外声称 ——
    fixture 是随机高斯 embedding + 随机交互,它只验证控制流,不承载任何真实结论。
    """

    retriever: str
    protocol: str
    data_source: str
    k: int
    n_queries: int
    n_items: int
    metrics: Dict[str, float]
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_reportable(self) -> bool:
        """这份报告的数字能不能对外说。"""
        return self.data_source not in ("fixture", "unknown")

    def to_json(self, path: Optional[str] = None) -> str:
        payload = asdict(self)
        payload["is_reportable"] = self.is_reportable
        # NaN 在 JSON 里非法,但它承载"没测"这个信息,不能被悄悄换成 0 或 null。
        # allow_nan=True 产出 NaN 字面量(Python/JS 的 JSON.parse 都能读回),
        # 保住"没测"与"测了是 0"的区别。
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def __repr__(self) -> str:  # pragma: no cover
        flag = "" if self.is_reportable else " [NOT REPORTABLE]"
        m = ", ".join(f"{k}={v:.4f}" for k, v in self.metrics.items())
        return f"EvalReport({self.retriever} on {self.data_source}: {m}{flag})"


def evaluate(
    retriever: Retriever,
    dataset: SequenceDataset,
    n_items: int,
    data_source: str,
    k: int = 10,
) -> EvalReport:
    """在完整 catalog 上评测一路召回。

    参数
    ----------
    retriever : 实现 Retriever 契约的召回器
    dataset : history → target(均为 item id)
    n_items : catalog 大小,写进报告以便日后判断数字可比性
    data_source : 数据来路,如 "fixture" / "amazon_beauty"。**必填** ——
        默认值会让人忘记它的存在,而这正是它要防的事
    k : top-K

    注意:没有 `n_negatives` 之类的参数,也不会有。见模块 docstring。
    """
    if len(dataset) == 0:
        raise ValueError("评测集为空,无法评测")
    if k < 1:
        raise ValueError(f"k 必须 >= 1,得到 {k}")

    result = retriever.retrieve(dataset.history, k=k)
    if result.n_queries != len(dataset):
        raise ValueError(
            f"召回返回 {result.n_queries} 条,与评测集 {len(dataset)} 条不一致"
        )

    return EvalReport(
        retriever=retriever.name,
        protocol=PROTOCOL_FULL_CATALOG,
        data_source=data_source,
        k=k,
        n_queries=len(dataset),
        n_items=int(n_items),
        metrics=compute_metrics(result.item_ids, dataset.target, k),
        diagnostics=dict(result.diagnostics),
    )
