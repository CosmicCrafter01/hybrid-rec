"""Tiny Amazon-like fixture,用于在缺失真实数据时验证控制流。

来源:抄自 rokyky/semantic-id-audit 的 `sida/data/fixture.py` 并改写,建仓后不再同步。
改写点:去掉 TF-IDF/SVD 占位(本项目 item embedding 由真实 encoder 或 fixture 高斯提供,
不需要第三条半吊子路径);metadata_summary 精简。

fixture 产出的任何数字都**不得**用于对外声称 —— 见 EvalReport.data_source 的守卫。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class AmazonFixture:
    """一个最小 Amazon-like 数据集。"""

    interactions: np.ndarray            # structured: user_id, item_id, ts
    item_metadata: Dict[int, Dict[str, str]]
    item_ids: np.ndarray
    popularity: np.ndarray              # 仅从 train 统计,不泄漏 val/test
    bucket: np.ndarray                  # 0=head, 1=mid, 2=tail
    embeddings: np.ndarray
    split: Dict[str, np.ndarray]        # train / val / test masks on interactions
    metadata_summary: Dict[str, object] = field(default_factory=dict)


def _config_hash(cfg: Dict[str, object]) -> str:
    raw = sorted((str(k), str(v)) for k, v in cfg.items())
    return hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:12]


def popularity_buckets(popularity: np.ndarray) -> np.ndarray:
    """按 popularity 划分 head(20%) / mid(30%) / tail(50%) 桶。"""
    pop = np.asarray(popularity, dtype=np.float64)
    n_items = int(len(pop))
    bucket = np.full(n_items, 2, dtype=np.int64)
    if n_items == 0:
        return bucket
    order = np.argsort(-pop)
    n_head = max(1, int(0.2 * n_items))
    n_mid = max(1, int(0.3 * n_items))
    bucket[order[:n_head]] = 0
    bucket[order[n_head : n_head + n_mid]] = 1
    return bucket


def make_amazon_fixture(
    n_items: int = 50,
    n_users: int = 20,
    interactions_per_user: int = 10,
    dim: int = 16,
    seed: int = 0,
    missing_metadata_rate: float = 0.1,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
) -> AmazonFixture:
    """构建最小 Amazon fixture。

    - split 按交互 timestamp 排序切分,保证时间顺序(不能用随机切,否则未来信息漏进 train);
    - popularity 仅从 train 统计;
    - 部分 item metadata 缺失,用于验证缺失处理路径。
    """
    rng = np.random.default_rng(seed)
    # user_id 用**字符串**,与真实 Amazon 的 reviewerID 同型。
    # 这不是装饰:fixture 的全部价值在于它走的是真实数据会走的那条路。曾经这里用 i8,
    # 于是 build_sequence_dataset 里的 int(user_id) 一路绿灯,真实数据一跑就炸 ——
    # 一个不忠实的 fixture 只提供虚假的安全感。
    dtype = [("user_id", "U64"), ("item_id", "i8"), ("ts", "i8")]
    rows = []
    for u in range(n_users):
        items = rng.integers(0, n_items, size=interactions_per_user)
        # 每个用户的时间戳互不重叠地散布,避免同 ts 导致排序不稳定
        ts = np.sort(rng.choice(10_000, size=interactions_per_user, replace=False))
        for k in range(interactions_per_user):
            rows.append((f"U{u:05d}", int(items[k]), int(ts[k])))
    interactions = np.array(rows, dtype=dtype)
    interactions = np.sort(interactions, order="ts", kind="stable")

    metadata: Dict[int, Dict[str, str]] = {}
    for item_id in range(n_items):
        if rng.random() < missing_metadata_rate:
            metadata[item_id] = {}
            continue
        metadata[item_id] = {
            "title": f"item_{item_id}_title",
            "description": f"item_{item_id}_description",
            "category": f"cat_{item_id % 5}",
        }

    embeddings = rng.normal(0, 1.0, size=(n_items, dim)).astype(np.float32)
    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = (embeddings / np.where(norm < 1e-9, 1.0, norm)).astype(np.float32)

    n = len(interactions)
    train_end = int(train_fraction * n)
    val_end = int((train_fraction + val_fraction) * n)
    idx = np.arange(n)
    split = {
        "train": idx < train_end,
        "val": (idx >= train_end) & (idx < val_end),
        "test": idx >= val_end,
    }

    popularity = np.zeros(n_items, dtype=np.float64)
    for iid in interactions["item_id"][split["train"]]:
        popularity[int(iid)] += 1.0

    return AmazonFixture(
        interactions=interactions,
        item_metadata=metadata,
        item_ids=np.arange(n_items, dtype=np.int64),
        popularity=popularity,
        bucket=popularity_buckets(popularity),
        embeddings=embeddings,
        split=split,
        metadata_summary={
            "user_count": int(n_users),
            "item_count": int(n_items),
            "interaction_count": int(n),
            "embedding_dim": int(dim),
            "source_type": "fixture",
            "config_hash": _config_hash(
                dict(n_items=n_items, n_users=n_users, seed=seed, dim=dim)
            ),
            "missing_metadata_items": int(sum(1 for m in metadata.values() if not m)),
        },
    )
