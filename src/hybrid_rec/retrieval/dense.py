"""稠密召回:双塔 + 全 catalog 内积检索。

**这是基线,不是卖点。** 刻意做简单:item 塔把内容 embedding 投影到检索空间,user 塔把
历史 item 的塔内表示 mean-pool 后过 MLP。训练用 in-batch 负例的 softmax 交叉熵。

但"简单"不等于"可以弱":一个弱基线打不出的增益不叫增益。若后续 fusion 声称有增益,
必须先确认 dense 自己在同一把尺子下的数字是体面的 —— 否则那增益只是基线太差的镜像。

关于 in-batch 负例
------------------
训练用 in-batch 负例是标准做法,与"评测必须全库"不冲突:前者是优化手段,后者是度量口径。
把它们混为一谈(用采样负例评测)才是错的 —— 见 evaluation/protocol.py。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hybrid_rec.retrieval.base import PAD_ITEM, RetrievalResult, Retriever


@dataclass
class DenseConfig:
    embed_dim: int = 64            # 检索空间维度
    hidden_dim: int = 128
    epochs: int = 20
    lr: float = 1e-3
    batch_size: int = 256
    temperature: float = 0.05      # softmax 温度;过大会让 in-batch 负例失去区分度
    seed: int = 0
    device: str = "cpu"


class _TwoTower(nn.Module):
    def __init__(self, item_dim: int, cfg: DenseConfig) -> None:
        super().__init__()
        self.item_tower = nn.Sequential(
            nn.Linear(item_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.embed_dim),
        )
        self.user_tower = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.embed_dim),
        )

    def encode_items(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_tower(x), dim=-1)

    def encode_users(self, hist_item_vecs: torch.Tensor) -> torch.Tensor:
        """hist_item_vecs: (B, L, embed_dim) → (B, embed_dim)。"""
        pooled = hist_item_vecs.mean(dim=1)
        return F.normalize(self.user_tower(pooled), dim=-1)


class DenseRetriever(Retriever):
    """双塔稠密召回。

    参数
    ----------
    item_embeddings : (n_items, dim) item 内容 embedding
    exclude_history : 是否把用户历史里出现过的 item 排除出候选。

        **这个开关必须与 generative 一路取值一致**,否则两路不可比 —— 一方过滤复购、
        另一方不过滤,Recall 差异里就混进了一个与方法无关的变量。默认 False(不过滤),
        因为 Amazon Beauty 存在真实复购,过滤会把正例本身删掉。
    """

    def __init__(
        self,
        item_embeddings: np.ndarray,
        config: Optional[DenseConfig] = None,
        exclude_history: bool = False,
    ) -> None:
        self.cfg = config or DenseConfig()
        self.item_embeddings = np.asarray(item_embeddings, dtype=np.float32)
        if self.item_embeddings.ndim != 2:
            raise ValueError(f"item_embeddings 必须为二维,实际 ndim={self.item_embeddings.ndim}")
        self.n_items = int(self.item_embeddings.shape[0])
        self.exclude_history = bool(exclude_history)
        torch.manual_seed(self.cfg.seed)
        self.model = _TwoTower(self.item_embeddings.shape[1], self.cfg)
        self._item_vecs: Optional[torch.Tensor] = None   # 训练后缓存的全库 item 表示

    @property
    def name(self) -> str:
        return "dense"

    def fit(self, histories: np.ndarray, targets: np.ndarray) -> "DenseRetriever":
        """用 in-batch 负例的 softmax 交叉熵训练。

        histories : (N, L) item id;targets : (N,) item id
        """
        dev = torch.device(self.cfg.device)
        self.model.to(dev).train()
        X = torch.as_tensor(self.item_embeddings, device=dev)
        hist = torch.as_tensor(np.asarray(histories), dtype=torch.long, device=dev)
        tgt = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=dev)
        n = hist.shape[0]
        if n == 0:
            raise ValueError("训练集为空,无法拟合 DenseRetriever")

        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        g = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(n, generator=g).to(dev)
            for i in range(0, n, self.cfg.batch_size):
                idx = perm[i : i + self.cfg.batch_size]
                if idx.numel() < 2:
                    continue                       # in-batch 负例至少要 2 条才有意义
                item_vecs = self.model.encode_items(X)
                u = self.model.encode_users(item_vecs[hist[idx]])      # (B, D)
                pos = item_vecs[tgt[idx]]                              # (B, D)
                logits = (u @ pos.T) / self.cfg.temperature            # (B, B) in-batch 负例
                labels = torch.arange(idx.numel(), device=dev)
                loss = F.cross_entropy(logits, labels)
                opt.zero_grad()
                loss.backward()
                opt.step()

        self.model.eval()
        with torch.no_grad():
            self._item_vecs = self.model.encode_items(X).detach()
        return self

    @torch.no_grad()
    def retrieve(self, histories: np.ndarray, k: int = 10) -> RetrievalResult:
        if self._item_vecs is None:
            raise RuntimeError("DenseRetriever 未训练,请先调用 fit()")
        dev = torch.device(self.cfg.device)
        hist = torch.as_tensor(np.asarray(histories), dtype=torch.long, device=dev)
        u = self.model.encode_users(self._item_vecs[hist])             # (N, D)
        scores = u @ self._item_vecs.T                                 # (N, n_items) 全 catalog

        if self.exclude_history:
            scores.scatter_(1, hist, -np.inf)

        k_eff = min(k, self.n_items)
        top_scores, top_items = scores.topk(k_eff, dim=1)
        items = top_items.cpu().numpy().astype(np.int64)
        vals = top_scores.cpu().numpy().astype(np.float64)

        if k_eff < k:   # catalog 比 k 还小:补哨兵,不重复真实 item
            n = items.shape[0]
            pad_i = np.full((n, k - k_eff), PAD_ITEM, dtype=np.int64)
            pad_s = np.full((n, k - k_eff), -np.inf, dtype=np.float64)
            items = np.concatenate([items, pad_i], axis=1)
            vals = np.concatenate([vals, pad_s], axis=1)

        return RetrievalResult(
            item_ids=items,
            scores=vals,
            diagnostics={"n_items_scored": self.n_items, "exclude_history": self.exclude_history},
        )
