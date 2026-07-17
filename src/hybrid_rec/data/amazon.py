"""Amazon Reviews 数据准备入口。

来源:抄自 rokyky/semantic-id-audit 的 `sida/data/amazon.py` 并改写,建仓后不再同步。
改写点:去掉 legacy `precomputed` 分支(SIDA 为兼容旧缓存保留,新仓库无历史包袱);
`prepare_amazon` 只保留 fixture / prepared 两源;一致性校验保留(那些是审计换来的教训)。

真实数据链路:`scripts/prepare_amazon.py` 清洗原始 Amazon Reviews 到 data/cache/,
本模块负责把缓存恢复成 PreparedAmazon。本机当前无缓存 → 走 fixture。
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from hybrid_rec.data.fixture import make_amazon_fixture, popularity_buckets


@dataclass
class PreparedAmazon:
    """一个已准备好的 Amazon-like 数据集。"""

    embeddings: np.ndarray
    popularity: np.ndarray
    bucket: np.ndarray
    item_ids: np.ndarray
    interactions: np.ndarray
    split: Dict[str, np.ndarray]
    metadata: Optional[Dict[int, Dict[str, str]]] = None
    metadata_summary: Dict[str, object] = field(default_factory=dict)

    @property
    def n_items(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def data_source(self) -> str:
        """报告里用来自证来路的字段。fixture 的数字不得对外声称。"""
        return str(self.metadata_summary.get("source_type", "unknown"))


def _load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_item_index(cache_dir: str) -> Dict[str, int]:
    path = os.path.join(cache_dir, "item_index.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 item 索引映射: {path}")
    return {str(k): int(v) for k, v in _load_json(path).items()}


def _load_popularity(cache_dir: str, n_items: int) -> np.ndarray:
    path = os.path.join(cache_dir, "item_popularity.csv")
    if not os.path.exists(path):
        return np.ones(n_items, dtype=np.float64)
    counts = np.zeros(n_items, dtype=np.float64)
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            idx = int(row.get("internal_index", row.get("idx", -1)))
            if 0 <= idx < n_items:
                counts[idx] = float(row.get("count", 0.0))
    return counts


def _load_interactions(cache_dir: str, item_index: Dict[str, int]) -> np.ndarray:
    path = os.path.join(cache_dir, "interactions.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 interactions 缓存: {path}")
    dtype = [("user_id", "U64"), ("item_id", "i8"), ("ts", "i8"), ("split", "U8")]
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw_item = str(row.get("item_id", ""))
            if raw_item not in item_index:
                continue
            rows.append((
                str(row.get("user_id", "")),
                int(item_index[raw_item]),
                int(row.get("timestamp", row.get("ts", 0))),
                str(row.get("split", "")).lower(),
            ))
    interactions = np.array(rows, dtype=dtype)
    if interactions.size == 0:
        return interactions
    return interactions[np.argsort(interactions["ts"], kind="stable")]


def _build_split_masks(interactions: np.ndarray) -> Dict[str, np.ndarray]:
    """从 interactions 的 split 列恢复掩码。

    与 SIDA 不同,这里**要求** split 列存在。SIDA 为兼容旧缓存保留了"按 metadata 计数
    近似切分"的退化路径,那条路径在计数口径错位时会静默切错(SIDA 的 L9)。新仓库无旧缓存,
    直接要求 split 列 —— 拒绝一个从一开始就不该存在的兼容负担。
    """
    split_values = np.char.lower(interactions["split"].astype("U8"))
    if not np.any(split_values != ""):
        raise ValueError(
            "interactions.csv 缺少 split 列。请重跑 scripts/prepare_amazon.py 生成带 split "
            "列的缓存 —— 本项目不提供按比例近似切分的退化路径(会静默切错)。"
        )
    return {
        "train": split_values == "train",
        "val": split_values == "val",
        "test": split_values == "test",
    }


def _load_embeddings(cache_dir: str, item_index: Dict[str, int], strict: bool = True) -> np.ndarray:
    """读取 item embedding,并做一致性校验。

    校验来自 SIDA 审计的教训:
    - 行数 vs item_index:不匹配说明 embedding 与 item 表错位,后续全盘皆错;
    - config_hash:embedding 构建时的配置与当前 prepared 缓存不一致 → 拒用旧缓存;
    - leakage_safe:embedding 若含 val/test 期文本,是时间泄漏,必须醒目告警。
    """
    emb_path = os.path.join(cache_dir, "item_embeddings.npy")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(
            f"未找到 item embedding: {emb_path}\n"
            "请先跑 scripts/prepare_amazon.py + scripts/build_embeddings.py,"
            "或用 prepare_amazon(source='fixture') 做干跑。"
        )
    emb = np.load(emb_path).astype(np.float32)
    n_emb = int(len(emb))

    if len(item_index) != n_emb:
        raise ValueError(
            f"embeddings 与 item_index 不一致:len(emb)={n_emb} 但 len(item_index)={len(item_index)}。"
            "请重跑 scripts/build_embeddings.py。"
        )

    meta_path = os.path.join(cache_dir, "item_embeddings_meta.json")
    if os.path.exists(meta_path):
        try:
            emb_meta = _load_json(meta_path)
        except (json.JSONDecodeError, OSError):
            emb_meta = {}
        meta_n = emb_meta.get("n_items")
        if meta_n is not None and int(meta_n) != n_emb:
            raise ValueError(
                f"embeddings 与其旁车 meta 不一致:emb 行数={n_emb} 但 meta.n_items={int(meta_n)}。"
                "请重跑 scripts/build_embeddings.py。"
            )
        prepared_meta_path = os.path.join(cache_dir, "metadata.json")
        prepared_hash = _load_json(prepared_meta_path).get("config_hash") if os.path.exists(prepared_meta_path) else None
        emb_hash = emb_meta.get("config_hash")
        if prepared_hash and emb_hash and str(prepared_hash) != str(emb_hash):
            msg = (
                f"embeddings 缓存过期:构建时 config_hash={emb_hash},当前 prepared "
                f"config_hash={prepared_hash}。请重跑 scripts/build_embeddings.py。"
            )
            if strict:
                raise ValueError(msg)
            print("[WARN] " + msg)
        if emb_meta.get("leakage_safe") is False:
            print(
                "[WARN] item embedding 构建时缺少 train_time_max,可能含 val/test 期评论文本"
                "(时间泄漏)。这会让下游指标虚高,建议重跑 prepare_amazon + build_embeddings。"
            )
    return emb


def prepare_amazon(
    source: str = "fixture",
    cache_dir: Optional[str] = None,
    strict: bool = True,
    **fixture_kwargs,
) -> PreparedAmazon:
    """统一数据准备入口。

    - ``source="prepared"``:从 data/cache/ 恢复真实 Amazon Beauty;
    - ``source="fixture"``:tiny fixture,验证控制流。fixture 数字不得对外声称。
    """
    if source == "prepared":
        if cache_dir is None:
            raise ValueError("source='prepared' 必须提供 cache_dir")
        item_index = _load_item_index(cache_dir)
        emb = _load_embeddings(cache_dir, item_index, strict=strict)
        popularity = _load_popularity(cache_dir, len(emb))
        interactions = _load_interactions(cache_dir, item_index)
        split = _build_split_masks(interactions)
        meta_path = os.path.join(cache_dir, "metadata.json")
        summary = _load_json(meta_path) if os.path.exists(meta_path) else {}
        return PreparedAmazon(
            embeddings=emb,
            popularity=popularity,
            bucket=popularity_buckets(popularity),
            item_ids=np.arange(len(emb), dtype=np.int64),
            interactions=interactions,
            split=split,
            metadata_summary={
                **summary,
                "source_type": "amazon_beauty",
                "cache_dir": cache_dir,
                "interaction_count_loaded": int(len(interactions)),
            },
        )

    if source != "fixture":
        raise ValueError(f"未知 source: {source!r}。可用:'fixture' / 'prepared'")

    fx = make_amazon_fixture(**fixture_kwargs)
    return PreparedAmazon(
        embeddings=fx.embeddings,
        popularity=fx.popularity,
        bucket=fx.bucket,
        item_ids=fx.item_ids,
        interactions=fx.interactions,
        split=fx.split,
        metadata=fx.item_metadata,
        metadata_summary=fx.metadata_summary,
    )
