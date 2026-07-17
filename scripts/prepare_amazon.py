"""Amazon Reviews 原始数据 → data/cache/ 清洗缓存。

来源:抄自 rokyky/semantic-id-audit 的 `scripts/prepare_amazon.py` 并改写,不再同步。

产出(供 hybrid_rec.data.prepare_amazon(source="prepared") 读取):
- ``interactions.csv``:user_id, item_id, timestamp, rating, split
- ``item_index.json``:raw asin → 内部连续下标
- ``item_popularity.csv``:item_id, internal_index, count, bucket(仅 train 统计)
- ``metadata.json``:口径、计数、config_hash

改写点
------
1. **删掉 `--split-seed`**。时间切分里没有任何随机性,这个参数从不被使用,却写进
   metadata,让人以为"换个 seed 能重跑另一种切分"。假旋钮比没有旋钮更坏;
2. **新增 `--split-mode`**,见下;
3. **`--count-scope` 默认改为 `all`**。SIDA 默认 `train`,那会把 train 期交互不足的
   item 整个踢出 catalog(冷启动 item 在 test 里凭空消失),且与"5-core"的通行定义不符。
   `all` 才是文献里 5-core 的意思。代价:catalog 的选取用到了全量交互信息(transductive),
   这是该领域的通行设定,metadata 里如实记录。

切分范式(--split-mode)
----------------------
- ``leave_one_out``(**默认**):每用户按时间排序,最后一次交互作 test、倒数第二作 val、
  其余作 train。这是 TIGER / SASRec / S3Rec 在 Amazon 上的通行切法 —— 默认它,
  你的数字才和文献同一口径,"跟 TIGER 差多少"才答得上来。

  **已知缺陷,必须清楚**:它存在跨用户的时间穿越 —— A 用户的 test item 可能早于
  B 用户的 train item,模型因此能"见过未来"。全文献都这么做,不代表它没这个毛病。

- ``global_temporal``:全局时间轴上按 70/15/15 切。无任何时间穿越,最贴近线上真实,
  但没有公开数字用这个口径,你的 Recall 会失去参照系。

两种都实现、都报,是最强的位置:主数字用 leave_one_out 与文献对话,
同时用 global_temporal 证明"我知道前者的缺陷,且严格口径下结论依然成立"。

用法
----
    python scripts/prepare_amazon.py --input data/raw/reviews_Beauty_5.json.gz
    python scripts/prepare_amazon.py --split-mode global_temporal --output data/cache/beauty_temporal

数据集(2014 版 5-core,字段 reviewerID/asin/unixReviewTime/overall/reviewText):
    https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

SPLIT_MODES = ("leave_one_out", "global_temporal")
COUNT_SCOPES = ("all", "train")

INTERACTION_DTYPE = [
    ("user_id", "U64"),
    ("item_id", "U32"),
    ("ts", "i8"),
    ("rating", "f8"),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Amazon Reviews → data/cache 清洗缓存")
    ap.add_argument("--input", default="data/raw/reviews_Beauty_5.json.gz",
                    help="原始 5-core 评论 gzip(每行一条 JSON)")
    ap.add_argument("--output", default="data/cache/amazon_beauty")
    ap.add_argument("--split-mode", choices=SPLIT_MODES, default="leave_one_out",
                    help="切分范式。leave_one_out=文献通行(默认);global_temporal=严格无穿越")
    ap.add_argument("--train-frac", type=float, default=0.7,
                    help="仅 global_temporal 模式使用")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="仅 global_temporal 模式使用")
    ap.add_argument("--min-item-interactions", type=int, default=5)
    ap.add_argument("--count-scope", choices=COUNT_SCOPES, default="all",
                    help="min-item-interactions 的计数口径。all=通行 5-core 定义(默认)")
    return ap.parse_args()


def parse_reviews(path: str) -> Tuple[np.ndarray, int]:
    """逐行读 JSON gzip → 按 ts 升序的结构化 interactions。"""
    rows: List[Tuple[str, str, int, float]] = []
    parse_errors = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            user = str(rec.get("reviewerID", ""))
            item = str(rec.get("asin", ""))
            if not user or not item:
                continue
            rows.append((
                user, item,
                int(rec.get("unixReviewTime", 0) or 0),
                float(rec.get("overall", 0.0) or 0.0),
            ))
    interactions = np.array(rows, dtype=INTERACTION_DTYPE)
    if interactions.size:
        interactions = interactions[np.argsort(interactions["ts"], kind="stable")]
    return interactions, parse_errors


def split_global_temporal(interactions: np.ndarray, train_frac: float, val_frac: float) -> np.ndarray:
    """全局时间轴上按比例切。interactions 须已按 ts 升序。"""
    n = len(interactions)
    train_end = int(train_frac * n)
    val_end = int((train_frac + val_frac) * n)
    labels = np.full(n, "test", dtype="U8")
    labels[:train_end] = "train"
    labels[train_end:val_end] = "val"
    return labels


def split_leave_one_out(interactions: np.ndarray) -> np.ndarray:
    """每用户:最后一次交互→test,倒数第二→val,其余→train。

    交互数 < 3 的用户全部归 train —— 留不出 val/test 就不留,而不是硬留一条把
    train 掏空。5-core 数据下这类用户本不该存在,但过滤后可能出现,不能假设它没有。
    """
    n = len(interactions)
    labels = np.full(n, "train", dtype="U8")
    by_user: Dict[str, List[int]] = defaultdict(list)
    for idx in range(n):
        by_user[str(interactions["user_id"][idx])].append(idx)

    for rows in by_user.values():
        # interactions 已按 ts 全局升序,故 rows 本身即该用户的时间序;
        # 但显式再排一次 —— 依赖"上游已排序"这种隐式前提是日后 bug 的温床。
        rows_sorted = sorted(rows, key=lambda r: int(interactions["ts"][r]))
        if len(rows_sorted) < 3:
            continue
        labels[rows_sorted[-1]] = "test"
        labels[rows_sorted[-2]] = "val"
    return labels


def compute_popularity(
    train_interactions: np.ndarray, n_items: int, item_index: Dict[str, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """popularity 仅从 train 统计 —— 用全量热度会顺着 resolver 把未来信息渗进召回。"""
    popularity = np.zeros(n_items, dtype=np.float64)
    for iid in train_interactions["item_id"]:
        idx = item_index.get(str(iid))
        if idx is not None:
            popularity[idx] += 1.0
    order = np.argsort(-popularity)
    bucket = np.full(n_items, 2, dtype=np.int64)
    if n_items:
        n_head = max(1, int(0.2 * n_items))
        n_mid = max(1, int(0.3 * n_items))
        bucket[order[:n_head]] = 0
        bucket[order[n_head : n_head + n_mid]] = 1
    return popularity, bucket


def config_hash(args: argparse.Namespace) -> str:
    """标识这份缓存的口径。build_embeddings 会比对它,防止新旧缓存混用。"""
    payload = {
        "split_mode": args.split_mode,
        "train_frac": args.train_frac if args.split_mode == "global_temporal" else None,
        "val_frac": args.val_frac if args.split_mode == "global_temporal" else None,
        "min_item_interactions": args.min_item_interactions,
        "count_scope": args.count_scope,
        "source_file": os.path.basename(args.input),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def main() -> int:
    args = parse_args()
    if not os.path.exists(args.input):
        print(f"[ERROR] 未找到原始文件: {args.input}")
        print("请先下载 Amazon 5-core 评论数据,例如 Beauty:")
        print("  https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz")
        return 2

    interactions, parse_errors = parse_reviews(args.input)
    if interactions.size == 0:
        print("[ERROR] 未解析出任何交互,请检查输入文件格式")
        return 2
    print(f"已解析 {len(interactions)} 条交互(解析错误 {parse_errors})")

    # --- 先过滤 item,再切分 ---------------------------------------------
    # 顺序不能反:过滤会改变用户序列的长度与末尾,而 leave_one_out 正是按末尾切的。
    # 先切后滤会让 test 的那一条可能被滤掉,split 与 catalog 就对不上了。
    if args.count_scope == "train":
        # 需要先有一个临时切分才能数 train 期 —— 用最终 split_mode 的切分口径,
        # 但此时尚未过滤。这条路径的口径本就绕,故非默认。
        provisional = (
            split_leave_one_out(interactions) if args.split_mode == "leave_one_out"
            else split_global_temporal(interactions, args.train_frac, args.val_frac)
        )
        counting_source = interactions[provisional == "train"]
    else:
        counting_source = interactions

    item_counts: Dict[str, int] = defaultdict(int)
    for iid in counting_source["item_id"]:
        item_counts[str(iid)] += 1
    min_n = args.min_item_interactions
    kept_items = sorted(iid for iid, c in item_counts.items() if c >= min_n)
    if not kept_items:
        print(f"[ERROR] 过滤后无 item 存活(min_item_interactions={min_n},口径={args.count_scope})")
        return 2
    kept_set = set(kept_items)
    item_index: Dict[str, int] = {iid: idx for idx, iid in enumerate(kept_items)}
    n_items = len(item_index)

    keep_mask = np.isin(interactions["item_id"].astype(str), kept_items)
    dropped = int(len(interactions) - keep_mask.sum())
    interactions = interactions[keep_mask]
    print(f"保留 item: {n_items}(交互 >= {min_n},计数口径={args.count_scope})")
    print(f"保留交互: {len(interactions)}  丢弃: {dropped}")

    # --- 切分 -------------------------------------------------------------
    if args.split_mode == "leave_one_out":
        split_labels = split_leave_one_out(interactions)
    else:
        split_labels = split_global_temporal(interactions, args.train_frac, args.val_frac)

    train = interactions[split_labels == "train"]
    if train.size == 0:
        print("[ERROR] 切分后 train 为空")
        return 2

    # train_time_max 仅在 global_temporal 下才是干净的时间边界。
    # leave_one_out 下 train 跨越全时间轴,该值不构成任何防泄漏保证 —— 故记为 None,
    # 而不是记一个看着像边界、实则毫无意义的数。build_embeddings 改用按 split 精确排除。
    train_time_max = int(train["ts"].max()) if args.split_mode == "global_temporal" else None

    popularity, bucket = compute_popularity(train, n_items, item_index)

    # --- 落盘 -------------------------------------------------------------
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "interactions.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["user_id", "item_id", "timestamp", "rating", "split"])
        for row, sp in zip(interactions, split_labels):
            w.writerow([row["user_id"], row["item_id"], int(row["ts"]), float(row["rating"]), sp])

    with open(os.path.join(args.output, "item_popularity.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "internal_index", "count", "bucket"])
        for iid, idx in item_index.items():
            w.writerow([iid, idx, int(popularity[idx]), int(bucket[idx])])

    with open(os.path.join(args.output, "item_index.json"), "w", encoding="utf-8") as fh:
        json.dump(item_index, fh, ensure_ascii=False)

    metadata = {
        "user_count": int(len(set(interactions["user_id"].astype(str)))),
        "item_count": int(n_items),
        "interaction_count_kept": int(len(interactions)),
        "interaction_count_dropped": int(dropped),
        "train_count": int(np.sum(split_labels == "train")),
        "val_count": int(np.sum(split_labels == "val")),
        "test_count": int(np.sum(split_labels == "test")),
        "split_mode": args.split_mode,
        "min_item_interactions": int(min_n),
        "filter_count_scope": args.count_scope,
        "train_time_max": train_time_max,
        "source_file": os.path.basename(args.input),
        "config_hash": config_hash(args),
        "caveats": (
            "leave_one_out 存在跨用户时间穿越(A 用户的 test item 可能早于 B 用户的 "
            "train item),这是文献通行设定但确有此缺陷;严格口径请用 --split-mode "
            "global_temporal 另跑一份对照。"
            if args.split_mode == "leave_one_out"
            else "global_temporal 无时间穿越,但无公开数字用此口径,Recall 缺少参照系。"
        ),
    }
    if args.split_mode == "global_temporal":
        metadata["train_frac"] = float(args.train_frac)
        metadata["val_frac"] = float(args.val_frac)

    with open(os.path.join(args.output, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)

    print(f"\n已写入 {args.output}")
    print(f"用户 {metadata['user_count']}  item {metadata['item_count']}  交互 {metadata['interaction_count_kept']}")
    print(f"切分({args.split_mode}): train={metadata['train_count']} "
          f"val={metadata['val_count']} test={metadata['test_count']}")
    print(f"config_hash: {metadata['config_hash']}")
    print("\n下一步:python scripts/build_embeddings.py --input " + args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
