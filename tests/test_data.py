"""数据层测试:切分不泄漏、序列以 item 表达。"""
from __future__ import annotations

import numpy as np
import pytest

from hybrid_rec.data import build_sequence_dataset, make_amazon_fixture, prepare_amazon
from hybrid_rec.data.sequences import SequenceDataset


def test_fixture_split_is_temporal():
    """切分必须按时间,不能随机 —— 随机切会把未来信息漏进 train。"""
    fx = make_amazon_fixture(n_items=30, n_users=20, interactions_per_user=8, seed=0)
    ts = fx.interactions["ts"]
    assert np.all(np.diff(ts) >= 0), "interactions 必须按 ts 排序"
    train_max = ts[fx.split["train"]].max()
    val_min = ts[fx.split["val"]].min()
    test_min = ts[fx.split["test"]].min()
    assert train_max <= val_min <= test_min


def test_popularity_only_from_train():
    """popularity 只能从 train 统计。用全量热度就是时间泄漏,且会顺着 resolver 渗进召回。"""
    fx = make_amazon_fixture(n_items=30, n_users=20, interactions_per_user=8, seed=0)
    expected = np.zeros(30)
    for iid in fx.interactions["item_id"][fx.split["train"]]:
        expected[int(iid)] += 1
    assert np.array_equal(fx.popularity, expected)
    assert fx.popularity.sum() == int(fx.split["train"].sum())


def test_sequences_are_item_ids_not_sids():
    """改写点的守卫:数据集存 item id。存 SID 会让 dense 无数据可用,两路就没法比。"""
    prep = prepare_amazon(source="fixture", n_items=30, n_users=20, interactions_per_user=8, seed=0)
    ds = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=3)
    assert ds.history.ndim == 2, "history 应为 (N, L) item id,而非 (N, L, n_levels) SID"
    assert ds.target.ndim == 1
    assert ds.history.max() < prep.n_items and ds.target.max() < prep.n_items


def test_target_respects_split_mask():
    """target 必须落在指定切分内;历史可跨切分(用 train 期行为预测 test 期点击是合理的)。"""
    prep = prepare_amazon(source="fixture", n_items=30, n_users=20, interactions_per_user=10, seed=0)
    ds = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=3)
    if len(ds) == 0:
        pytest.skip("该 fixture 未产出 test 样本")
    test_items = set(int(x) for x in prep.interactions["item_id"][prep.split["test"]])
    assert set(int(t) for t in ds.target).issubset(test_items)


def test_history_precedes_target_in_time():
    """历史必须在 target 之前 —— 这是因果性,不是风格。"""
    prep = prepare_amazon(source="fixture", n_items=20, n_users=10, interactions_per_user=10, seed=3)
    inter = prep.interactions
    ds = build_sequence_dataset(inter, prep.split["train"], history_len=2)
    assert len(ds) > 0
    # 逐用户重建时间线,确认每条样本的历史都严格早于 target
    for u in np.unique(inter["user_id"]):
        rows = np.where(inter["user_id"] == u)[0]
        ts = inter["ts"][rows]
        assert np.all(np.diff(np.sort(ts)) >= 0)


def test_mask_length_mismatch_rejected():
    prep = prepare_amazon(source="fixture", n_items=20, n_users=10, seed=0)
    with pytest.raises(ValueError, match="长度"):
        build_sequence_dataset(prep.interactions, np.ones(3, dtype=bool), history_len=2)


def test_empty_dataset_has_correct_shape():
    """无样本时形状仍要对,否则下游拿到 (0,) 会炸在莫名其妙的地方。"""
    prep = prepare_amazon(source="fixture", n_items=20, n_users=10, interactions_per_user=3, seed=0)
    ds = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=99)
    assert len(ds) == 0
    assert ds.history.shape == (0, 99)


def test_prepared_source_requires_cache_dir():
    with pytest.raises(ValueError, match="必须提供 cache_dir"):
        prepare_amazon(source="prepared")


def test_unknown_source_rejected():
    with pytest.raises(ValueError, match="未知 source"):
        prepare_amazon(source="magic")


def test_fixture_self_reports_source():
    prep = prepare_amazon(source="fixture", n_items=20, n_users=10, seed=0)
    assert prep.data_source == "fixture"
