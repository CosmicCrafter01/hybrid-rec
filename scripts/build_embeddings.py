"""从 Amazon 评论文本构建 item 内容 embedding(RQ-VAE 与 dense item 塔的输入)。

来源:抄自 rokyky/semantic-id-audit 的 `scripts/build_embeddings.py` 并**实质改写**,不再同步。

方法:TF-IDF → truncated SVD(LSA),产出 ``item_embeddings.npy`` + 旁车 meta。

改写点(三处,都不是风格问题)
------------------------------
1. **真的做 SVD**。SIDA 的 docstring 写"TF-IDF + 随机 SVD",但代码里没有任何 SVD ——
   只是 TF-IDF 加权的随机投影。名字里的 SVD 是假的。这里用
   `scipy.sparse.linalg.svds` 真做,scipy 本就是依赖;

2. **`--allow-leakage` 真的拦得住**。SIDA 的同名开关是空的(其 help 自陈"默认也会
   退回,此开关仅为语义明确")—— 加不加都照样退回全量、照样泄漏。一个不做事的开关
   比没有开关更坏,它让人以为泄漏被挡住了。这里:拿不到 train 归属就**直接退出**,
   除非显式 `--allow-leakage`;

3. **防泄漏改用按 split 精确排除**,不用全局时间截断。SIDA 靠 `train_time_max` 砍掉
   "未来评论",那只在全局时序切分下成立;leave_one_out 下 train 跨越整条时间轴,
   时间截断毫无意义。这里直接读 `interactions.csv` 的 split 列,只用 **train** 那些
   评论的文本 —— 两种切分模式下都精确。

为什么必须防
------------
item embedding 会被 RQ-VAE 编成 SID,而 SID 既是生成器的输入特征、又是它的预测目标。
若 embedding 里混进了 val/test 期的评论文本,模型就是在用答案的一部分预测答案,
下游指标会虚高,且这种虚高极难在结果里被看出来。

用法
----
    python scripts/build_embeddings.py --input data/cache/amazon_beauty \
        --raw data/raw/reviews_Beauty_5.json.gz --dim 128
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from collections import Counter
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Amazon 评论文本 → item embedding")
    ap.add_argument("--input", default="data/cache/amazon_beauty",
                    help="prepare_amazon.py 的输出目录(含 item_index.json / interactions.csv)")
    ap.add_argument("--raw", default="data/raw/reviews_Beauty_5.json.gz")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--max-features", type=int, default=50_000,
                    help="TF-IDF 词表上限(按文档频率取 top-N),控制内存")
    ap.add_argument("--min-df", type=int, default=2,
                    help="词至少出现在几个 item 文档里才入表(去掉一次性噪声词)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-leakage", action="store_true",
                    help="显式允许用 val/test 期评论构建 embedding(会造成时间泄漏)。"
                         "不加则拿不到 train 归属时直接退出。")
    ap.add_argument("--method", choices=("tfidf", "sbert"), default="tfidf",
                    help="embedding 后端。tfidf=词袋+SVD(默认,零外部依赖);"
                         "sbert=sentence-transformer 深度语义(需 pip install sentence-transformers)")
    ap.add_argument("--sbert-model", default="all-MiniLM-L6-v2",
                    help="--method sbert 时的模型名(384 维,轻量,约 80MB)")
    return ap.parse_args()


def load_train_review_keys(cache_dir: str) -> Tuple[Set[Tuple[str, str]], Dict[str, int]]:
    """读 interactions.csv,返回 train 交互的 (user_id, item_id) 键集合。

    这个键集合就是"哪些评论允许被用来构建 embedding"的精确答案 —— 比时间截断准,
    且不依赖切分模式。
    """
    path = os.path.join(cache_dir, "interactions.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 {path},请先运行 scripts/prepare_amazon.py")
    train_keys: Set[Tuple[str, str]] = set()
    split_counts: Dict[str, int] = Counter()
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if "split" not in (reader.fieldnames or []):
            raise ValueError(
                f"{path} 缺少 split 列。请重跑 scripts/prepare_amazon.py —— "
                "没有 split 就无法确定哪些评论属于 train,也就无法防泄漏。"
            )
        for row in reader:
            sp = str(row.get("split", "")).lower()
            split_counts[sp] += 1
            if sp == "train":
                train_keys.add((str(row["user_id"]), str(row["item_id"])))
    return train_keys, dict(split_counts)


def collect_train_texts(
    raw_path: str, item_index: Dict[str, int], train_keys: Set[Tuple[str, str]], allow_leakage: bool
) -> Tuple[List[str], Dict[str, int]]:
    """扫原始评论,只保留 train 交互对应的评论文本,按 item 聚合。"""
    docs: Dict[int, List[str]] = {idx: [] for idx in item_index.values()}
    stats = Counter()
    with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                stats["parse_errors"] += 1
                continue
            item_id = str(rec.get("asin", ""))
            if item_id not in item_index:
                continue                       # 该 item 已被 5-core 过滤掉
            stats["reviews_on_kept_items"] += 1
            user_id = str(rec.get("reviewerID", ""))
            if not allow_leakage and (user_id, item_id) not in train_keys:
                stats["dropped_non_train"] += 1
                continue
            text = str(rec.get("reviewText", "") or "")
            if not text:
                stats["empty_text"] += 1
                continue
            docs[item_index[item_id]].append(text)
            stats["kept"] += 1
    corpus = [" ".join(docs[i]) for i in range(len(item_index))]
    stats["items_with_text"] = sum(1 for d in corpus if d)
    return corpus, dict(stats)


def tfidf_matrix(corpus: List[str], max_features: int, min_df: int) -> Tuple[csr_matrix, int]:
    """构建 L2 归一的 TF-IDF 稀疏矩阵 (n_items, n_vocab)。"""
    tokenized = [doc.lower().split() for doc in corpus]
    df = Counter()
    for toks in tokenized:
        df.update(set(toks))
    vocab_terms = [t for t, c in df.items() if c >= min_df]
    vocab_terms.sort(key=lambda t: (-df[t], t))          # 按文档频率取 top-N,平票按字典序保证可复现
    vocab_terms = vocab_terms[:max_features]
    vocab: Dict[str, int] = {t: i for i, t in enumerate(vocab_terms)}
    n_vocab = len(vocab)
    if n_vocab == 0:
        raise ValueError("TF-IDF 词表为空,无法构建 embedding(检查 --min-df 与文本覆盖)")

    n_docs = len(corpus)
    indptr, indices, data = [0], [], []
    for toks in tokenized:
        tf = Counter(w for w in toks if w in vocab)
        for term, count in tf.items():
            idf = np.log((n_docs + 1) / (df[term] + 1)) + 1.0
            indices.append(vocab[term])
            data.append(float(count) * idf)
        indptr.append(len(indices))
    X = csr_matrix((data, indices, indptr), shape=(n_docs, n_vocab), dtype=np.float64)

    norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    norms[norms < 1e-9] = 1.0
    X = csr_matrix(X.multiply(1.0 / norms[:, None]))
    return X, n_vocab


def truncated_svd(X: csr_matrix, dim: int, seed: int, n_iter: int = 5, oversample: int = 10) -> np.ndarray:
    """randomized truncated SVD(LSA):返回 U*S 作为 item 表示,再 L2 归一。

    为什么不用 `scipy.sparse.linalg.svds`
    ------------------------------------
    svds 走 ARPACK,在**秩亏**输入上会 `Fatal Python error: Aborted` —— 不是抛异常,
    是直接把整个解释器打死。而秩亏在这里完全可能发生:若过半 item 没有 train 期评论,
    它们的 TF-IDF 行全为零,矩阵秩远低于 `dim`。那时训练会跑到一半整个进程消失,
    且没有任何可捕获的错误。

    randomized SVD(Halko et al. 2011,也是 sklearn TruncatedSVD 的默认解法)对秩亏
    是优雅降级:多余成分的奇异值趋近 0,结果照样可用。同 seed 可复现。
    """
    k = min(dim, min(X.shape))
    if k < 1:
        raise ValueError(f"SVD 维度无效:dim={dim},矩阵 shape={X.shape}")
    if k < dim:
        print(f"[WARN] dim={dim} 超出矩阵尺寸上限,降为 {k}")

    rng = np.random.default_rng(seed)
    n_features = X.shape[1]
    p = min(k + oversample, n_features)                  # 过采样,提高子空间捕获质量

    Q = rng.normal(size=(n_features, p))
    Q = X @ Q                                            # (n_docs, p)
    # 幂迭代:放大主奇异方向,让 TF-IDF 这种奇异值衰减平缓的矩阵也能被准确截断
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Q)
        Q = X.T @ Q
        Q, _ = np.linalg.qr(Q)
        Q = X @ Q
    Q, _ = np.linalg.qr(Q)                               # (n_docs, p) 正交基

    B = (Q.T @ X)                                        # (p, n_features)
    B = np.asarray(B.todense()) if hasattr(B, "todense") else np.asarray(B)
    Ub, s, _ = np.linalg.svd(B, full_matrices=False)
    emb = (Q @ Ub[:, :k]) * s[:k]                        # U*S

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return (emb / np.where(norms < 1e-9, 1.0, norms)).astype(np.float32)


def _zero_empty_and_normalize(emb: np.ndarray, corpus: List[str]) -> np.ndarray:
    """无 train 文本的 item 置零向量(与 TF-IDF 路径口径一致),再 L2 归一。

    空文本 item 必须是零向量 —— 它没有信息,不该被 sbert 编成某个"平均语义"混进 SID 空间。
    保持和 tfidf 路径一致,两种后端的下游才可比。
    """
    emb = np.asarray(emb, dtype=np.float32).copy()
    for i, text in enumerate(corpus):
        if not text.strip():
            emb[i] = 0.0
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return (emb / np.where(norms < 1e-9, 1.0, norms)).astype(np.float32)


def encode_sbert(corpus: List[str], model_name: str, encoder=None) -> np.ndarray:
    """用 sentence-transformer 把每个 item 的聚合文本编成深度语义向量。

    动机:TF-IDF 是词袋,Beauty 评论词汇高度同质 → item 挤成一团 → 量化必然大量碰撞
    (真实数据碰撞率 86%)。深度语义 embedding 能把内容相近但不同的 item 分开,是**唯一
    直击碰撞根因**的一招(其余改进都在 RQ-VAE 之后)。

    ⚠️ 代价(负担转移):embedding 变强 → SID 变独特 → 生成器命中更难,SID recall 可能
    不升反降。净效果不确定,**必须用 gen.diagnose 盯 sid_recall / resolver_precision 实测**,
    不能只看碰撞率降了就宣布胜利。

    encoder 参数仅供测试注入(避免下真实模型);生产走 sentence-transformers。
    """
    if encoder is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "--method sbert 需要 sentence-transformers:pip install sentence-transformers。"
                "不想装就用默认 --method tfidf。"
            ) from exc
        model = SentenceTransformer(model_name)
        encoder = lambda texts: model.encode(  # noqa: E731
            texts, batch_size=64, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=False,
        )
    emb = np.asarray(encoder(list(corpus)), dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(corpus):
        raise ValueError(f"sbert 编码结果形状异常:{emb.shape},期望 ({len(corpus)}, D)")
    return _zero_empty_and_normalize(emb, corpus)


def main() -> int:
    args = parse_args()
    index_path = os.path.join(args.input, "item_index.json")
    if not os.path.exists(index_path):
        print(f"[ERROR] 未找到 {index_path},请先运行 scripts/prepare_amazon.py")
        return 2
    if not os.path.exists(args.raw):
        print(f"[ERROR] 未找到原始文件 {args.raw}")
        return 2
    with open(index_path, "r", encoding="utf-8") as fh:
        item_index: Dict[str, int] = json.load(fh)
    n_items = len(item_index)

    try:
        train_keys, split_counts = load_train_review_keys(args.input)
    except (FileNotFoundError, ValueError) as exc:
        if not args.allow_leakage:
            print(f"[ERROR] {exc}")
            print("\n拿不到 train 归属就无法防泄漏。要么修好缓存,要么显式 --allow-leakage "
                  "接受泄漏(那样产出的 embedding 会让下游指标虚高,且难以察觉)。")
            return 2
        print(f"[WARN] {exc}")
        train_keys = set()

    leakage_safe = not args.allow_leakage
    if args.allow_leakage:
        print("[WARN][时间泄漏] --allow-leakage 已开启:val/test 期评论文本会进入 item 表示。"
              "\n         SID 既是特征又是 target,这构成时间泄漏,下游指标会虚高。"
              "\n         该状态会写进 item_embeddings_meta.json 的 leakage_safe=false。")
    else:
        print(f"[防泄漏] 只用 train 交互对应的评论。split 计数:{split_counts}")

    corpus, stats = collect_train_texts(args.raw, item_index, train_keys, args.allow_leakage)
    print(f"评论统计:{stats}")
    coverage = stats.get("items_with_text", 0) / max(n_items, 1)
    print(f"文本覆盖:{stats.get('items_with_text', 0)}/{n_items} ({coverage:.1%})")
    if coverage < 0.5:
        print("[WARN] 过半 item 没有 train 期评论文本,其 embedding 将是零向量 → "
              "RQ-VAE 会把它们编到同一个 SID(碰撞)。这不是 bug,但会显著影响结论,"
              "报数时必须说明。")

    if args.method == "sbert":
        print(f"[sbert] 编码 {n_items} 个 item 文本(model={args.sbert_model})...")
        emb = encode_sbert(corpus, args.sbert_model)
        method_tag = f"sbert:{args.sbert_model}"
        print(f"[sbert] 完成 shape={emb.shape}")
    else:
        X, n_vocab = tfidf_matrix(corpus, args.max_features, args.min_df)
        print(f"TF-IDF: shape={X.shape} nnz={X.nnz} vocab={n_vocab}")
        emb = truncated_svd(X, args.dim, args.seed)
        method_tag = "tfidf+truncated_svd"

    out_path = os.path.join(args.input, "item_embeddings.npy")
    np.save(out_path, emb)
    print(f"已写入 {out_path} shape={emb.shape}")

    prepared_hash = None
    meta_path = os.path.join(args.input, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            prepared_hash = json.load(fh).get("config_hash")

    emb_meta = {
        "n_items": int(n_items),
        "dim": int(emb.shape[1]),
        "config_hash": prepared_hash,       # 与 prepared 缓存对齐,防新旧混用
        "leakage_safe": bool(leakage_safe),
        "method": method_tag,
        "max_features": int(args.max_features),
        "min_df": int(args.min_df),
        "seed": int(args.seed),
        "text_coverage": float(coverage),
    }
    emb_meta_path = os.path.join(args.input, "item_embeddings_meta.json")
    with open(emb_meta_path, "w", encoding="utf-8") as fh:
        json.dump(emb_meta, fh, ensure_ascii=False, indent=2)
    print(f"已写入 {emb_meta_path}")
    print("\n下一步:prepare_amazon(source='prepared', cache_dir='%s')" % args.input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
