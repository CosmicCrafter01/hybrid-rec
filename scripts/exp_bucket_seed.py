"""分桶诊断 + 种子敏感性 —— 诊断的自然终局 + 结果稳定性证明。

三件事(第三件协同 resolver 消融已在 exp_cooccurrence_resolver.py 做过,这里不重复):
1. **分桶 Recall**:按 target item 的热度桶(head/mid/tail)分组看 Recall,验证"碰撞是 tail
   短板"的理论预测 —— 预期 tail 桶最低;
2. **种子敏感性**:变模型初始化 seed 跑 dense,报均值±std,证明结果不是偶然
   (determinism 固定单线程,同 seed 逐位一致;这里变 seed 看不同初始化的方差)。

⚠️ fixture 不承载结论(随机高斯 + 随机热度),真实分桶画像在 Amazon Beauty 上跑
(source="prepared",bucket 用真实 popularity 分桶)。

    python scripts/exp_bucket_seed.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from hybrid_rec.data import build_sequence_dataset, prepare_amazon  # noqa: E402
from hybrid_rec.determinism import set_determinism                  # noqa: E402
from hybrid_rec.evaluation import BUCKET_NAMES, recall_at_k, recall_by_bucket  # noqa: E402
from hybrid_rec.retrieval import DenseConfig, DenseRetriever        # noqa: E402

K = 10


def main() -> None:
    set_determinism(seed=42)
    prep = prepare_amazon(source="fixture", n_items=400, n_users=250,
                          interactions_per_user=16, dim=32, seed=0)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=5)
    test = build_sequence_dataset(prep.interactions, prep.split["test"], history_len=5)
    print(f"[data] source={prep.data_source} n_items={prep.n_items} test={len(test)}")

    dense = DenseRetriever(prep.embeddings, DenseConfig(epochs=10, seed=0)).fit(train.history, train.target)
    items = dense.retrieve(test.history, k=K).item_ids

    # --- 1. 分桶 Recall ---
    print("\n=== 分桶 Recall@10(按 target item 热度桶)===")
    print(f"  总体 Recall@{K} = {recall_at_k(items, test.target, K):.4f}")
    by_bucket = recall_by_bucket(items, test.target, prep.bucket, k=K)
    for b in sorted(by_bucket):
        r, n = by_bucket[b]
        print(f"  {BUCKET_NAMES.get(b, b):>4} 桶: Recall@{K}={r:.4f}  (n={n})")
    print("  预期(真实数据):tail 桶最低 —— 冷门 item 训练信号少、易挤进大碰撞组,是碰撞理论的直接验证")

    # --- 2. 种子敏感性 ---
    print("\n=== 种子敏感性(变初始化 seed 跑 dense)===")
    recalls = []
    for s in (0, 1, 2):
        set_determinism(seed=42)                       # 固定全局(数据/单线程),只变模型 seed
        d = DenseRetriever(prep.embeddings, DenseConfig(epochs=10, seed=s)).fit(train.history, train.target)
        r = recall_at_k(d.retrieve(test.history, k=K).item_ids, test.target, K)
        recalls.append(r)
        print(f"  seed={s}: Recall@{K}={r:.4f}")
    arr = np.asarray(recalls)
    print(f"  均值±std = {arr.mean():.4f} ± {arr.std():.4f}")
    print("  预期(真实数据):std 很小(<0.002)→ 结果稳定,不是偶然")

    print("\n注:fixture 不承载结论。真实分桶画像在 Amazon Beauty 上跑(source='prepared')。")
    print("协同 resolver 消融见 scripts/exp_cooccurrence_resolver.py(同生成器换 resolver 的隔离对照)。")


if __name__ == "__main__":
    main()
