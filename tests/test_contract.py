"""Retriever 契约测试 —— 地基的承重墙。

这些测试保护的不是某个函数,而是"两路可比"这个前提。前提塌了,后面所有实验结论作废。
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from hybrid_rec.data import build_sequence_dataset, prepare_amazon
from hybrid_rec.retrieval import PAD_ITEM, DenseConfig, DenseRetriever, GenerativeConfig, GenerativeRetriever
from hybrid_rec.retrieval.base import RetrievalResult, pad_to_k
from hybrid_rec.sid import RQVAE, SIDResolver


@pytest.fixture(scope="module")
def world():
    """一套 fixture 数据 + 两路训练好的召回器。"""
    prep = prepare_amazon(source="fixture", n_items=40, n_users=30, interactions_per_user=10, dim=16, seed=0)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=3)
    test = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=3)

    rq = RQVAE(in_dim=prep.embeddings.shape[1], latent_dim=8, codebook_size=16, n_levels=2)
    rq.fit(prep.embeddings, epochs=5, seed=0)
    sid_codes = rq.assign_ids(prep.embeddings)

    resolver = SIDResolver(sid_codes, popularity=prep.popularity, strategy="popularity", seed=0)
    gen = GenerativeRetriever(
        sid_codes, resolver,
        GenerativeConfig(codebook_size=16, n_levels=2, epochs=3, beam_width=8, seed=0),
    ).fit(train.history, train.target)
    dense = DenseRetriever(prep.embeddings, DenseConfig(epochs=3, seed=0)).fit(train.history, train.target)
    return prep, train, test, dense, gen


def test_two_branches_output_is_homogeneous(world):
    """两路输出必须同构 —— 否则无从比较,更无从融合。"""
    prep, _, test, dense, gen = world
    k = 10
    r_dense = dense.retrieve(test.history, k=k)
    r_gen = gen.retrieve(test.history, k=k)

    assert r_dense.item_ids.shape == r_gen.item_ids.shape == (len(test), k)
    assert r_dense.item_ids.dtype == r_gen.item_ids.dtype == np.int64
    for r in (r_dense, r_gen):
        valid = r.item_ids[r.valid_mask()]
        assert valid.min() >= 0 and valid.max() < prep.n_items, "候选必须落在 catalog 的合法 id 空间内"


def test_sid_never_leaks_out_of_contract(world):
    """SID 是 generative 的内部表示,不得出现在契约里。"""
    _, _, test, _, gen = world
    result = gen.retrieve(test.history, k=5)

    field_names = {f.name for f in dataclasses.fields(RetrievalResult)}
    assert field_names == {"item_ids", "scores", "diagnostics"}
    assert not any("sid" in f.lower() for f in field_names)
    # item_ids 是一维 id,不是 (N, k, n_levels) 的 SID
    assert result.item_ids.ndim == 2


def test_scores_aligned_and_descending(world):
    """分数与候选对齐且降序 —— 融合要靠它,顺序错了融合就是错的。"""
    _, _, test, dense, gen = world
    for r in (dense.retrieve(test.history, k=8), gen.retrieve(test.history, k=8)):
        assert r.scores.shape == r.item_ids.shape
        for row in r.scores:
            finite = row[np.isfinite(row)]
            assert np.all(np.diff(finite) <= 1e-9), f"分数未降序:{row}"


def test_pad_slots_have_neg_inf_score():
    """哨兵位分数必须是 -inf,否则融合会把补位当成弱正例。"""
    items, scores = pad_to_k([7, 3], [0.9, 0.5], k=5)
    assert items == [7, 3, PAD_ITEM, PAD_ITEM, PAD_ITEM]
    assert scores[:2] == [0.9, 0.5]
    assert all(s == -np.inf for s in scores[2:])


def test_pad_does_not_fill_real_items():
    """候选不足时补哨兵,不得补真实 item —— 蒙中就是白送 Recall。"""
    n_items = 3
    prep = prepare_amazon(source="fixture", n_items=n_items, n_users=10, interactions_per_user=8, dim=8, seed=1)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=2)
    dense = DenseRetriever(prep.embeddings, DenseConfig(epochs=2, seed=0)).fit(train.history, train.target)

    r = dense.retrieve(train.history, k=10)     # k > catalog
    assert r.item_ids.shape[1] == 10
    for row in r.item_ids:
        real = [int(x) for x in row if x != PAD_ITEM]
        assert len(real) == n_items, "真实候选数不该超过 catalog 大小"
        assert len(set(real)) == len(real), "补位不得重复真实 item"


def test_result_shape_validation():
    """契约自身的守卫:shape 不一致必须当场报错,而不是留到评测时才错。"""
    with pytest.raises(ValueError, match="shape 不一致"):
        RetrievalResult(item_ids=np.zeros((2, 3), dtype=np.int64), scores=np.zeros((2, 4)))
