"""合法 SID 前缀树 —— 把生成式解码约束在真实存在的语义 ID 空间内。

来源:抄自 rokyky/semantic-id-audit 的 `sida/models/trie.py`(见上游 PR #2),建仓后不再同步。

为什么建仓即带:无约束 beam search 在 `codebook_size ** n_levels` 的全空间取 topk,而合法
SID 只有 `n_items` 个。cb=1024/L=3 时解码空间 ≈1.07e9 而合法 SID ≈8.5e3(合法比例 ~8e-6),
beam 位置几乎全被"形状合法但不对应任何 item"的 SID 占满,Recall 塌陷。这是解码协议缺陷,
与生成器容量无关。SIDA 曾把它读成"离线指标越好、下游越差"的假反向,代价是几个月的错误归因。

碰撞正交性:多个 item 共享同一 SID 时,trie 只记一次。trie 只回答"哪些 SID 合法";
碰撞后如何落到具体 item 由 resolver 负责(见 sid/resolver.py)。
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, Sequence, Set, Tuple

import numpy as np

Codes = Tuple[int, ...]


class SIDTrie:
    """由合法 SID 目录构建的前缀树。

    参数
    ----------
    sids : array-like, shape (n_items, n_levels)
        raw SID code(未做特殊 token 偏移)。重复行(碰撞)自动去重。

    >>> trie = SIDTrie(np.array([[1, 2, 3], [1, 5, 6]]))
    >>> sorted(trie.next_codes(()))
    [1]
    >>> sorted(trie.next_codes((1,)))
    [2, 5]
    >>> trie.is_legal((1, 2, 3))
    True
    """

    def __init__(self, sids) -> None:
        arr = np.asarray(sids, dtype=np.int64)
        if arr.ndim != 2:
            raise ValueError(f"SIDTrie 需要二维 (n_items, n_levels) 数组,实际 ndim={arr.ndim}")
        if arr.shape[0] == 0:
            raise ValueError("SIDTrie 目录为空,无法构建")
        self._n_levels = int(arr.shape[1])
        if self._n_levels == 0:
            raise ValueError("SIDTrie 需要 n_levels >= 1")

        children: Dict[Codes, Set[int]] = {}
        legal: Set[Codes] = set()
        for row in arr:
            codes: Codes = tuple(int(x) for x in row)
            legal.add(codes)
            for t in range(self._n_levels):
                children.setdefault(codes[:t], set()).add(codes[t])

        # 冻结,避免调用方误改内部状态
        self._children: Dict[Codes, FrozenSet[int]] = {k: frozenset(v) for k, v in children.items()}
        self._legal: FrozenSet[Codes] = frozenset(legal)

    def next_codes(self, prefix: Sequence[int] | Iterable[int]) -> FrozenSet[int]:
        """给定前缀,返回目录中出现过的合法后继码集合。

        `prefix=()` 返回所有合法首码。前缀不在目录中时返回空集(该 beam 应被丢弃)。
        """
        return self._children.get(tuple(int(x) for x in prefix), frozenset())

    def is_legal(self, codes: Sequence[int] | Iterable[int]) -> bool:
        """完整 SID 是否存在于目录中。"""
        return tuple(int(x) for x in codes) in self._legal

    @property
    def n_levels(self) -> int:
        return self._n_levels

    @property
    def n_legal(self) -> int:
        """去重后的合法 SID 数量(<= n_items,碰撞越多差距越大)。"""
        return len(self._legal)

    def __len__(self) -> int:
        return self.n_legal

    def __repr__(self) -> str:  # pragma: no cover
        return f"SIDTrie(n_legal={self.n_legal}, n_levels={self.n_levels})"
