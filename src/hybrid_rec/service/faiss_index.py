"""稠密向量索引 —— FAISS(可选)或 numpy 暴力(默认兜底)。

工业召回的稠密路走近似最近邻索引(FAISS)而非全量暴力。本模块把它抽成一个后端:
装了 faiss 就用 `IndexFlatIP`(精确内积,可换 IVF/HNSW 近似),没装就退回 numpy 暴力——
两者接口一致,服务链路无感。

**为什么可选**:faiss 是 C++ 扩展、需单独安装,不该成为跑通项目的硬门槛。numpy 暴力在
12k item 规模完全够用(全库一次矩阵乘),FAISS 的价值在更大 catalog 与延迟约束下才显现——
所以这里既给工业标准的 FAISS 接口,又保证不装也能跑。
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class DenseIndex:
    """L2 归一后内积检索的稠密索引。faiss 可用则用之,否则 numpy 暴力。"""

    def __init__(self, embeddings: np.ndarray, use_faiss: bool = True) -> None:
        self.embeddings = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))
        self.n_items, self.dim = self.embeddings.shape
        self._faiss_index = None
        self.backend = "numpy"
        if use_faiss:
            try:
                import faiss  # type: ignore
                index = faiss.IndexFlatIP(self.dim)   # 精确内积;大规模可换 IndexIVFFlat/HNSW
                index.add(self.embeddings)
                self._faiss_index = index
                self.backend = "faiss:IndexFlatIP"
            except ImportError:
                self.backend = "numpy"                # 未装 faiss,静默退回暴力(不是错误)

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (scores, item_ids),各 shape (N, k),按分数降序。"""
        q = np.ascontiguousarray(np.asarray(queries, dtype=np.float32))
        k_eff = min(k, self.n_items)
        if self._faiss_index is not None:
            scores, ids = self._faiss_index.search(q, k_eff)
            return scores, ids.astype(np.int64)
        # numpy 暴力:全库内积 + topk
        sims = q @ self.embeddings.T                  # (N, n_items)
        ids = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]
        # argpartition 不保证组内有序,再按分数排一次
        order = np.argsort(-np.take_along_axis(sims, ids, axis=1), axis=1)
        ids = np.take_along_axis(ids, order, axis=1)
        scores = np.take_along_axis(sims, ids, axis=1)
        return scores, ids.astype(np.int64)

    def footprint_bytes(self) -> int:
        """索引内存占用(字节)。工业上关心索引能不能装进内存 —— 这是服务指标之一。"""
        return int(self.embeddings.nbytes)


def build_dense_index(embeddings: np.ndarray, use_faiss: bool = True) -> DenseIndex:
    return DenseIndex(embeddings, use_faiss=use_faiss)
