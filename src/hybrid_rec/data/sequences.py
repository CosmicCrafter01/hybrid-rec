"""history → next-item 样本构造。

来源:抄自 rokyky/semantic-id-audit 的 `build_sequence_dataset` 并**实质改写**,不再同步。

改写点(重要):SIDA 的 SequenceDataset 里 history/target 存的是 **SID code**,因为 SIDA
只关心生成器能否念出 SID。本项目的 Retriever 契约要求两路在 **item** 上可比,而 dense
根本没有 SID —— 所以这里 history/target 一律存 **item id**。

SID 是 generative 一路的内部表示,由它自己用 `sid_codes[item_ids]` 查表得到。
这不是风格偏好:若数据集存 SID,dense 就得凭空造一个 SID,或者两路各用一套数据集
——那样任何对比都不成立。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SequenceDataset:
    """history → target 样本集,全部以 item id 表达。

    history : (N, history_len) item id
    target  : (N,) item id
    """

    history: np.ndarray
    target: np.ndarray

    def __len__(self) -> int:
        return int(self.target.shape[0])

    @property
    def history_len(self) -> int:
        return int(self.history.shape[1])


def build_sequence_dataset(
    interactions: np.ndarray,
    split_mask: np.ndarray,
    history_len: int = 5,
    max_examples: Optional[int] = None,
) -> SequenceDataset:
    """从交互流构造 history → target 样本。

    `split_mask` 选定 **target** 所在的切分;历史窗口始终取该 target 之前、同一用户的
    真实时间顺序交互 —— 历史可以跨切分(用户在 train 期的行为当然可以用来预测 test 期的
    下一次点击),但 target 必须落在指定切分内。

    参数
    ----------
    interactions : structured array,含 user_id / item_id / ts
    split_mask : (n_interactions,) bool,标记哪些交互可作 target
    """
    n = len(interactions)
    mask = np.asarray(split_mask, dtype=bool)
    if len(mask) != n:
        raise ValueError(f"split_mask 长度 {len(mask)} 与 interactions 长度 {n} 不一致")
    if history_len < 1:
        raise ValueError(f"history_len 必须 >= 1,得到 {history_len}")

    # user_id 不做类型转换:真实 Amazon 的 reviewerID 是字符串(如 A1YJEY40YUW4SE),
    # 只有 fixture 曾经用整数。这里只把它当不透明的分组键 —— 任何 int()/str() 强转
    # 都会在某一侧炸掉,而那一侧多半是真实数据那侧。
    user_rows: Dict[Any, List[int]] = {}
    for idx in range(n):
        user_rows.setdefault(interactions["user_id"][idx].item(), []).append(idx)

    histories: List[np.ndarray] = []
    targets: List[int] = []

    for rows in user_rows.values():
        rows_sorted = sorted(rows, key=lambda r: int(interactions["ts"][r]))
        if len(rows_sorted) <= history_len:
            continue
        for pos in range(history_len, len(rows_sorted)):
            target_row = rows_sorted[pos]
            if not mask[target_row]:
                continue
            hist_rows = rows_sorted[pos - history_len : pos]
            histories.append(interactions["item_id"][hist_rows].astype(np.int64))
            targets.append(int(interactions["item_id"][target_row]))
            if max_examples is not None and len(targets) >= max_examples:
                return SequenceDataset(
                    history=np.asarray(histories, dtype=np.int64),
                    target=np.asarray(targets, dtype=np.int64),
                )

    if not targets:
        return SequenceDataset(
            history=np.zeros((0, history_len), dtype=np.int64),
            target=np.zeros(0, dtype=np.int64),
        )
    return SequenceDataset(
        history=np.asarray(histories, dtype=np.int64),
        target=np.asarray(targets, dtype=np.int64),
    )
