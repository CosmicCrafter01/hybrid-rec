"""SID → item 解析(碰撞消歧)。

**本模块是新写的,不是抄来的** —— SIDA 的 resolver 是"评测口径"(算 1/g 期望贡献),
本项目的 resolver 是"线上组件"(真的要挑出一个 item 返回给用户)。两者形似而神不同。

为什么接口不接受 target
-----------------------
一个 SID 若对应 g 个 item,最诱人的作弊是:把 g 个全填进候选,目标在其中就算命中。
那等于用碰撞换 Recall —— 码本越烂、碰撞越多,候选越"丰富",Recall 反而越好看。

所以 `resolve()` 的签名里**没有** target/label。这不是靠自觉,是协议层排除:
拿不到答案,就没法照着答案挑。碰撞的代价因此老老实实压在 generative 一侧,
这正是它该待的地方 —— 碰撞是语义 ID 方案的固有成本,不该在评测口径里被藏掉。

history 是合法输入,target 不是
------------------------------
`resolve()` 可接受 `history`(用户过去的 item 序列)—— 这**不违反**"不看 target"的协议。
history 是用户**已知的过去**,target 是**要预测的未来答案**,两者有本质区别:用 history
消歧是任何线上系统都会做的事,用 target 消歧是照答案作弊。`cooccurrence` 策略用 history,
其余策略忽略它。签名里永远没有 target。

策略
----
- ``random``:组内均匀随机(受 seed 控制,可复现)。期望命中概率 1/g,是碰撞代价的**无偏估计**;
- ``popularity``:组内按训练集热度取 top。一个真实系统会做的事,也是默认策略;
- ``cooccurrence``:用 item-item 协同共现在组内挑与用户历史行为最相关的 item。信号**正交于
  content**(context resolver 用 content 失败后的替代);无协同信号时回退 popularity;
- ``strict``:g>1 直接判无法解析(返回 -1)。**诊断模式**,不是线上策略 ——
  它回答"如果完全不猜,还剩多少",用来给碰撞代价定上界。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from hybrid_rec.sid.cooccurrence import CooccurrenceIndex

Codes = Tuple[int, ...]

STRATEGIES = ("popularity", "random", "cooccurrence", "strict")

# 无法解析时的哨兵。与 Retriever 契约的补位哨兵一致 —— 评测视其为未命中。
UNRESOLVED = -1


class SIDResolver:
    """把 SID 解析为具体 item id。

    参数
    ----------
    sid_codes : (n_items, n_levels) 每个 item 的 SID
    popularity : (n_items,) | None
        `popularity` 策略必需。**必须只从训练集统计** —— 用全量热度就是时间泄漏。
    strategy : "popularity" | "random" | "strict"
    seed : random 策略的随机种子(保证可复现)
    """

    def __init__(
        self,
        sid_codes: np.ndarray,
        popularity: Optional[np.ndarray] = None,
        strategy: str = "popularity",
        seed: int = 0,
        cooccurrence: Optional[CooccurrenceIndex] = None,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"未知 strategy: {strategy!r}。可用:{', '.join(STRATEGIES)}")
        codes = np.asarray(sid_codes, dtype=np.int64)
        if codes.ndim != 2:
            raise ValueError(f"sid_codes 必须为二维 (n_items, n_levels),实际 ndim={codes.ndim}")
        # popularity 与 cooccurrence 都需要热度:前者直接用,后者作无协同信号时的回退
        if strategy in ("popularity", "cooccurrence") and popularity is None:
            raise ValueError(f"strategy={strategy!r} 必须提供 popularity(且只能从训练集统计)")
        if strategy == "cooccurrence" and cooccurrence is None:
            raise ValueError("strategy='cooccurrence' 必须提供 cooccurrence 索引")

        self.strategy = strategy
        self.n_items = int(codes.shape[0])
        self.n_levels = int(codes.shape[1])
        self._rng = np.random.default_rng(seed)
        self._seed = int(seed)
        self.cooccurrence = cooccurrence

        groups: Dict[Codes, List[int]] = {}
        for item_id, row in enumerate(codes):
            groups.setdefault(tuple(int(x) for x in row), []).append(item_id)

        # popularity / cooccurrence 都按热度预排:前者解析即取首个,后者作回退顺序
        if strategy in ("popularity", "cooccurrence"):
            pop = np.asarray(popularity, dtype=np.float64)
            if len(pop) != self.n_items:
                raise ValueError(f"popularity 长度 {len(pop)} 与 item 数 {self.n_items} 不一致")
            for key in groups:
                # 热度相同的 item 按 id 升序,保证可复现(否则 sort 的稳定性成了隐式依赖)
                groups[key] = sorted(groups[key], key=lambda i: (-pop[i], i))

        self._groups: Dict[Codes, List[int]] = groups

    def group_size(self, sid: Sequence[int]) -> int:
        """该 SID 的碰撞组大小 g。不在目录中返回 0。"""
        return len(self._groups.get(tuple(int(x) for x in sid), ()))

    def resolve(self, sid: Sequence[int], history: Optional[Sequence[int]] = None) -> int:
        """把一个 SID 解析为 item id。解析不了返回 `UNRESOLVED`(-1)。

        注意签名:有 `history`(合法输入),但**没有 target 参数**,也不会有。见模块 docstring ——
        history 是用户已知的过去,target 是要预测的答案,前者可用、后者禁止。
        """
        group = self._groups.get(tuple(int(x) for x in sid))
        if not group:
            return UNRESOLVED                      # 非法 SID(约束解码下不应出现)
        if len(group) == 1:
            return int(group[0])                   # 无碰撞,所有策略在此一致
        if self.strategy == "strict":
            return UNRESOLVED                      # 诊断模式:不猜
        if self.strategy == "popularity":
            return int(group[0])                   # 已按热度降序预排
        if self.strategy == "cooccurrence":
            return self._resolve_cooccurrence(group, history)
        return int(self._rng.choice(group))        # random

    def _resolve_cooccurrence(self, group: List[int], history: Optional[Sequence[int]]) -> int:
        """用协同共现在组内挑与历史最相关的 item;无信号则回退 popularity(组已按热度预排)。"""
        if history is not None:
            hist = np.asarray(history, dtype=np.int64)
            if hist.size > 0:
                scores = [self.cooccurrence.score(item, hist) for item in group]
                best = max(scores)
                if best > 0.0:
                    # 平分时取组内更热的(group 已按热度降序),保证可复现
                    return int(group[int(np.argmax(scores))])
        return int(group[0])                       # 回退:无历史 / 无协同信号 → 最热

    def resolve_many(
        self, sids: Sequence[Sequence[int]], histories: Optional[Sequence[Sequence[int]]] = None
    ) -> List[int]:
        """批量解析,保持顺序。histories 提供时逐条传入(cooccurrence 策略用)。"""
        if histories is None:
            return [self.resolve(s) for s in sids]
        return [self.resolve(s, h) for s, h in zip(sids, histories)]

    def reset(self) -> None:
        """重置随机状态。同一 resolver 跑两轮评测时调用,保证两轮可比。"""
        self._rng = np.random.default_rng(self._seed)

    @property
    def n_unique_sids(self) -> int:
        return len(self._groups)

    @property
    def collision_rate(self) -> float:
        """落在碰撞组(g>1)里的 item 占比。"""
        if self.n_items == 0:
            return float("nan")
        collided = sum(len(g) for g in self._groups.values() if len(g) > 1)
        return float(collided / self.n_items)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"SIDResolver(strategy={self.strategy!r}, n_items={self.n_items}, "
            f"n_unique_sids={self.n_unique_sids}, collision_rate={self.collision_rate:.4f})"
        )
