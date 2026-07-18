"""prepare_amazon.py / build_embeddings.py 的端到端测试。

用合成的 reviews gzip 跑完整链路。没有真实数据集也能验证的东西:切分范式、
防泄漏、缓存能否被 loader 读回 —— 这些都是逻辑,不是数据。

真实数据只影响数字,不影响这些逻辑对不对。
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"

sys.path.insert(0, str(SCRIPTS))
from build_embeddings import (  # noqa: E402
    encode_sbert, load_train_review_keys, tfidf_matrix, truncated_svd,
)
from prepare_amazon import split_global_temporal, split_leave_one_out  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
from hybrid_rec.data import build_sequence_dataset, prepare_amazon  # noqa: E402


def _make_raw_reviews(path: Path, n_users: int = 30, n_items: int = 20, per_user: int = 8) -> None:
    """造一个 Amazon-2014 格式的合成 reviews gzip。"""
    rng = np.random.default_rng(0)
    ts = 1_000_000
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for u in range(n_users):
            items = rng.choice(n_items, size=per_user, replace=False)
            for j, it in enumerate(items):
                ts += rng.integers(1, 100)
                rec = {
                    "reviewerID": f"U{u:03d}",
                    "asin": f"I{int(it):03d}",
                    "unixReviewTime": int(ts),
                    "overall": float(rng.integers(1, 6)),
                    "reviewText": f"review of item {int(it)} word{int(it) % 7} common text sample",
                }
                fh.write(json.dumps(rec) + "\n")


# --- 切分逻辑(纯函数,不需要跑脚本)----------------------------------------


def _interactions(users, items, tss):
    dtype = [("user_id", "U64"), ("item_id", "U32"), ("ts", "i8"), ("rating", "f8")]
    rows = [(u, i, t, 5.0) for u, i, t in zip(users, items, tss)]
    arr = np.array(rows, dtype=dtype)
    return arr[np.argsort(arr["ts"], kind="stable")]


def test_leave_one_out_holds_out_last_two_per_user():
    inter = _interactions(
        ["A", "A", "A", "A", "B", "B", "B"],
        ["i1", "i2", "i3", "i4", "j1", "j2", "j3"],
        [1, 2, 3, 4, 1, 2, 3],
    )
    labels = split_leave_one_out(inter)
    for user in ("A", "B"):
        rows = np.where(inter["user_id"] == user)[0]
        rows = rows[np.argsort(inter["ts"][rows])]
        assert labels[rows[-1]] == "test"
        assert labels[rows[-2]] == "val"
        assert all(labels[r] == "train" for r in rows[:-2])


def test_leave_one_out_keeps_short_users_entirely_in_train():
    """交互 <3 的用户留不出 val/test 就不留 —— 硬留会把 train 掏空。"""
    inter = _interactions(["A", "A"], ["i1", "i2"], [1, 2])
    labels = split_leave_one_out(inter)
    assert list(labels) == ["train", "train"]


def test_global_temporal_split_is_ordered():
    inter = _interactions(["A"] * 10, [f"i{i}" for i in range(10)], list(range(10)))
    labels = split_global_temporal(inter, train_frac=0.7, val_frac=0.15)
    assert list(labels) == ["train"] * 7 + ["val"] + ["test"] * 2
    # 时间上严格不穿越
    assert inter["ts"][labels == "train"].max() < inter["ts"][labels == "test"].min()


def test_leave_one_out_does_cross_users_in_time():
    """诚实地测出 leave_one_out 的已知缺陷:跨用户时间穿越确实存在。

    这条不是在测 bug,是在把"我们知道它有这个毛病"钉进测试 —— 免得日后有人
    把 leave_one_out 的数字当成无泄漏的数字来吹。
    """
    # A 早期活跃,B 晚期活跃:A 的 test 早于 B 的 train
    inter = _interactions(
        ["A", "A", "A", "B", "B", "B"],
        ["i1", "i2", "i3", "j1", "j2", "j3"],
        [1, 2, 3, 100, 101, 102],
    )
    labels = split_leave_one_out(inter)
    train_ts = inter["ts"][labels == "train"]
    test_ts = inter["ts"][labels == "test"]
    assert test_ts.min() < train_ts.max(), "leave_one_out 本就存在跨用户时间穿越"


# --- 端到端:两个脚本 + loader ----------------------------------------------


@pytest.fixture(scope="module")
def prepared_cache(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("amazon")
    raw = tmp / "reviews.json.gz"
    _make_raw_reviews(raw)
    cache = tmp / "cache"

    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "prepare_amazon.py"),
         "--input", str(raw), "--output", str(cache), "--min-item-interactions", "3"],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert r.returncode == 0, f"prepare_amazon 失败:\n{r.stdout}\n{r.stderr}"

    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "build_embeddings.py"),
         "--input", str(cache), "--raw", str(raw), "--dim", "8", "--min-df", "1"],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert r.returncode == 0, f"build_embeddings 失败:\n{r.stdout}\n{r.stderr}"
    return cache


def test_prepare_writes_all_artifacts(prepared_cache):
    for name in ("interactions.csv", "item_index.json", "item_popularity.csv",
                 "metadata.json", "item_embeddings.npy", "item_embeddings_meta.json"):
        assert (prepared_cache / name).exists(), f"缺少产物 {name}"


def test_metadata_records_split_mode_and_caveats(prepared_cache):
    meta = json.loads((prepared_cache / "metadata.json").read_text(encoding="utf-8"))
    assert meta["split_mode"] == "leave_one_out"
    assert "时间穿越" in meta["caveats"], "leave_one_out 的已知缺陷必须写进 metadata"
    assert meta["train_time_max"] is None, \
        "leave_one_out 下 train 跨越全时间轴,train_time_max 不构成防泄漏保证,应为 None"


def test_embeddings_meta_declares_leakage_safe(prepared_cache):
    meta = json.loads((prepared_cache / "item_embeddings_meta.json").read_text(encoding="utf-8"))
    assert meta["leakage_safe"] is True
    assert meta["method"] == "tfidf+truncated_svd"


def test_embedding_config_hash_matches_prepared(prepared_cache):
    """两份 meta 的 config_hash 必须对齐,否则新旧缓存会被混用。"""
    prepared = json.loads((prepared_cache / "metadata.json").read_text(encoding="utf-8"))
    emb = json.loads((prepared_cache / "item_embeddings_meta.json").read_text(encoding="utf-8"))
    assert emb["config_hash"] == prepared["config_hash"]


def test_loader_reads_prepared_cache(prepared_cache):
    """闭环:脚本产出的缓存能被 prepare_amazon(source='prepared') 读回。"""
    prep = prepare_amazon(source="prepared", cache_dir=str(prepared_cache))
    assert prep.data_source == "amazon_beauty"
    assert prep.n_items > 0
    assert len(prep.embeddings) == prep.n_items
    assert set(prep.split) == {"train", "val", "test"}
    assert prep.split["train"].sum() > 0

    ds = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=2)
    assert ds.history.ndim == 2 and ds.target.ndim == 1


def test_popularity_from_train_only(prepared_cache):
    """popularity 只能从 train 统计 —— 否则未来热度会顺着 resolver 渗进召回。"""
    prep = prepare_amazon(source="prepared", cache_dir=str(prepared_cache))
    meta = json.loads((prepared_cache / "metadata.json").read_text(encoding="utf-8"))
    assert prep.popularity.sum() == meta["train_count"]


def test_train_review_keys_exclude_val_test(prepared_cache):
    """防泄漏的核心:train 键集合不含任何 val/test 交互。"""
    keys, counts = load_train_review_keys(str(prepared_cache))
    assert len(keys) == counts["train"]
    assert counts["val"] > 0 and counts["test"] > 0

    import csv as _csv
    with open(prepared_cache / "interactions.csv", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            if row["split"] in ("val", "test"):
                assert (row["user_id"], row["item_id"]) not in keys, \
                    "val/test 交互不得出现在 train 键集合里"


def test_build_embeddings_refuses_without_split_column(tmp_path):
    """--allow-leakage 必须真的是个闸门:不加就不许在拿不到 train 归属时继续。"""
    raw = tmp_path / "reviews.json.gz"
    _make_raw_reviews(raw, n_users=10, n_items=6, per_user=4)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "item_index.json").write_text(json.dumps({"I000": 0, "I001": 1}), encoding="utf-8")
    # 无 split 列的 interactions.csv
    (cache / "interactions.csv").write_text("user_id,item_id,timestamp\nU000,I000,1\n", encoding="utf-8")

    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "build_embeddings.py"),
         "--input", str(cache), "--raw", str(raw), "--dim", "4"],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert r.returncode == 2, "缺 split 列时必须拒绝构建,而不是退回全量"
    assert "allow-leakage" in (r.stdout + r.stderr)


def test_loader_rejects_cache_without_split_column(tmp_path):
    """SIDA 的'按比例近似切分'退化路径已被砍掉:缺 split 列直接报错。"""
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "item_index.json").write_text(json.dumps({"I000": 0}), encoding="utf-8")
    np.save(cache / "item_embeddings.npy", np.zeros((1, 4), dtype=np.float32))
    (cache / "interactions.csv").write_text(
        "user_id,item_id,timestamp,split\nU000,I000,1,\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="缺少 split 列"):
        prepare_amazon(source="prepared", cache_dir=str(cache))


# --- TF-IDF / SVD ------------------------------------------------------------


def test_svd_is_actually_svd():
    """SIDA 的 docstring 写 'SVD' 但代码只做随机投影。这里验证真做了 SVD:
    对低秩输入,SVD 应精确还原其秩结构 —— 随机投影做不到。
    """
    # 构造秩为 2 的文档矩阵:两组文档各自共享词
    corpus = ["alpha beta"] * 5 + ["gamma delta"] * 5
    X, n_vocab = tfidf_matrix(corpus, max_features=100, min_df=1)
    emb = truncated_svd(X, dim=4, seed=0)
    assert emb.shape == (10, 4)
    # 同组文档表示应几乎相同,异组应显著不同
    same = float(np.dot(emb[0], emb[4]))
    diff = float(np.dot(emb[0], emb[9]))
    assert same > 0.99, f"同组文档表示应几乎一致,得到 {same}"
    assert diff < 0.5, f"异组文档表示应可区分,得到 {diff}"


def test_tfidf_is_l2_normalized():
    X, _ = tfidf_matrix(["a b c", "b c d", "x y z"], max_features=100, min_df=1)
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    assert np.allclose(norms, 1.0, atol=1e-9)


def test_tfidf_min_df_filters_singletons():
    X, n_vocab = tfidf_matrix(["a b", "a c", "a d"], max_features=100, min_df=2)
    assert n_vocab == 1, "只有 'a' 出现在 >=2 个文档里"


def test_empty_vocab_rejected():
    with pytest.raises(ValueError, match="词表为空"):
        tfidf_matrix(["", ""], max_features=10, min_df=1)


def test_svd_is_reproducible():
    corpus = [f"item {i % 3} text word{i % 5}" for i in range(12)]
    X, _ = tfidf_matrix(corpus, max_features=50, min_df=1)
    a = truncated_svd(X, dim=4, seed=7)
    b = truncated_svd(X, dim=4, seed=7)
    assert np.allclose(a, b), "同 seed 必须可复现"


# --- sbert 深度 embedding 后端(可选依赖,用 fake encoder 测接口,不下真实模型)-------


def test_sbert_normalizes_and_zeros_empty_text():
    """无 train 文本的 item 必须是零向量(与 tfidf 路径口径一致),非空行 L2 归一。"""
    corpus = ["good product", "", "nice item"]

    def fake_encoder(texts):
        return np.array([[3.0, 4.0], [5.0, 5.0], [0.0, 2.0]])   # 每行一个向量

    emb = encode_sbert(corpus, "fake", encoder=fake_encoder)
    assert np.allclose(emb[1], 0.0), "空文本 item 应为零向量,不该被编成某个平均语义"
    assert np.allclose(emb[0], [0.6, 0.8]), "非空行应 L2 归一([3,4]/5)"
    assert abs(np.linalg.norm(emb[2]) - 1.0) < 1e-6


def test_sbert_rejects_wrong_shape():
    """编码结果行数与 corpus 不符必须报错,而不是让错位的 embedding 混进下游。"""
    def bad_encoder(texts):
        return np.zeros((2, 4))                                 # 行数不对

    with pytest.raises(ValueError, match="形状异常"):
        encode_sbert(["a", "b", "c"], "fake", encoder=bad_encoder)
