"""评测协议测试:尺子本身必须先是对的。"""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from hybrid_rec.data import build_sequence_dataset, prepare_amazon
from hybrid_rec.evaluation import EvalReport, evaluate, ndcg_at_k, recall_at_k
from hybrid_rec.evaluation.protocol import PROTOCOL_FULL_CATALOG
from hybrid_rec.retrieval import DenseConfig, DenseRetriever, GenerativeConfig, GenerativeRetriever
from hybrid_rec.retrieval.base import PAD_ITEM
from hybrid_rec.sid import RQVAE, SIDResolver


def test_recall_is_hitrate_under_single_positive():
    items = np.array([[5, 1, 2], [3, 4, 9]])
    targets = np.array([1, 7])                  # 第一条命中,第二条未命中
    assert recall_at_k(items, targets, k=3) == 0.5


def test_ndcg_equals_log_discount_of_hit_rank():
    """单正例下 IDCG=1,NDCG = 1/log2(rank+2)。"""
    items = np.array([[9, 1, 2]])
    targets = np.array([1])                     # 命中于 rank=1
    assert abs(ndcg_at_k(items, targets, k=3) - 1.0 / np.log2(3.0)) < 1e-12

    hit_first = np.array([[1, 9, 2]])           # rank=0 → NDCG=1.0
    assert abs(ndcg_at_k(hit_first, targets, k=3) - 1.0) < 1e-12


def test_miss_contributes_zero_to_both():
    items = np.array([[9, 8, 7]])
    targets = np.array([1])
    assert recall_at_k(items, targets, k=3) == 0.0
    assert ndcg_at_k(items, targets, k=3) == 0.0


def test_hit_outside_k_does_not_count():
    items = np.array([[9, 8, 1]])
    targets = np.array([1])
    assert recall_at_k(items, targets, k=2) == 0.0     # 命中在 rank=2,超出 k=2
    assert recall_at_k(items, targets, k=3) == 1.0


def test_pad_sentinel_never_counts_as_hit():
    """哨兵位不得计为命中。真实 id 非负让这条冗余 —— 但冗余的防线和没有防线是两回事。"""
    items = np.array([[PAD_ITEM, PAD_ITEM]])
    targets = np.array([PAD_ITEM])
    assert recall_at_k(items, targets, k=2) == 0.0
    assert ndcg_at_k(items, targets, k=2) == 0.0


def test_protocol_has_no_sampled_negatives_entry():
    """采样负例在协议层面就不存在 —— 一个不存在的参数才是真的不会被误用。"""
    params = set(inspect.signature(evaluate).parameters)
    assert not (params & {"n_negatives", "num_negatives", "negative_samples", "sample_negatives"}), \
        f"评测不得提供采样负例入口,当前参数:{params}"


def test_data_source_is_required():
    """data_source 必填。有默认值就会被忘记,而这正是它要防的事。"""
    sig = inspect.signature(evaluate)
    assert sig.parameters["data_source"].default is inspect.Parameter.empty


@pytest.fixture(scope="module")
def world():
    prep = prepare_amazon(source="fixture", n_items=40, n_users=30, interactions_per_user=10, dim=16, seed=0)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=3)
    test = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=3)
    rq = RQVAE(in_dim=16, latent_dim=8, codebook_size=16, n_levels=2)
    rq.fit(prep.embeddings, epochs=5, seed=0)
    sid_codes = rq.assign_ids(prep.embeddings)
    resolver = SIDResolver(sid_codes, popularity=prep.popularity, strategy="popularity", seed=0)
    gen = GenerativeRetriever(
        sid_codes, resolver, GenerativeConfig(codebook_size=16, n_levels=2, epochs=3, beam_width=8, seed=0)
    ).fit(train.history, train.target)
    dense = DenseRetriever(prep.embeddings, DenseConfig(epochs=3, seed=0)).fit(train.history, train.target)
    return prep, test, dense, gen


def test_fixture_report_is_not_reportable(world):
    """fixture 的数字不得对外声称,报告自己得知道这件事。"""
    prep, test, dense, _ = world
    report = evaluate(dense, test, n_items=prep.n_items, data_source=prep.data_source, k=10)
    assert report.data_source == "fixture"
    assert report.is_reportable is False
    assert report.protocol == PROTOCOL_FULL_CATALOG


def test_real_data_source_would_be_reportable():
    report = EvalReport(
        retriever="dense", protocol=PROTOCOL_FULL_CATALOG, data_source="amazon_beauty",
        k=10, n_queries=100, n_items=8500, metrics={"recall_at_10": 0.04},
    )
    assert report.is_reportable is True


def test_report_json_keeps_protocol_and_source(world):
    prep, test, dense, _ = world
    report = evaluate(dense, test, n_items=prep.n_items, data_source=prep.data_source, k=5)
    payload = json.loads(report.to_json().replace("NaN", "null"))
    assert payload["protocol"] == PROTOCOL_FULL_CATALOG
    assert payload["data_source"] == "fixture"
    assert payload["is_reportable"] is False


def test_nan_survives_json_roundtrip():
    """NaN 承载'没测'这个信息,不得被悄悄换成 0 —— 那会把'没测'读成'测了没问题'。"""
    report = EvalReport(
        retriever="generative", protocol=PROTOCOL_FULL_CATALOG, data_source="fixture",
        k=10, n_queries=1, n_items=10, metrics={"recall_at_10": 0.0},
        diagnostics={"illegal_sid_rate": float("nan")},
    )
    text = report.to_json()
    assert "NaN" in text, "NaN 必须以 NaN 落盘,不能变成 0/null"


def test_both_branches_evaluate_under_same_ruler(world):
    """两路在同一把尺子下都能产出报告,且自述同一协议。"""
    prep, test, dense, gen = world
    r_dense = evaluate(dense, test, n_items=prep.n_items, data_source=prep.data_source, k=10)
    r_gen = evaluate(gen, test, n_items=prep.n_items, data_source=prep.data_source, k=10)

    assert r_dense.protocol == r_gen.protocol == PROTOCOL_FULL_CATALOG
    assert r_dense.n_items == r_gen.n_items == prep.n_items
    assert r_dense.n_queries == r_gen.n_queries == len(test)
    assert set(r_dense.metrics) == set(r_gen.metrics)
    for r in (r_dense, r_gen):
        for v in r.metrics.values():
            assert 0.0 <= v <= 1.0, f"{r.retriever} 指标越界:{r.metrics}"
    assert r_gen.diagnostics["illegal_sid_rate"] == 0.0


def test_empty_dataset_rejected(world):
    from hybrid_rec.data.sequences import SequenceDataset
    prep, _, dense, _ = world
    empty = SequenceDataset(history=np.zeros((0, 3), dtype=np.int64), target=np.zeros(0, dtype=np.int64))
    with pytest.raises(ValueError, match="评测集为空"):
        evaluate(dense, empty, n_items=prep.n_items, data_source="fixture", k=10)
