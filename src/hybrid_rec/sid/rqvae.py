"""RQ-VAE:多级残差向量量化,把 item 内容 embedding 编成多级语义 ID。

来源:抄自 rokyky/semantic-id-audit 的 `sida/tokenizer/rqvae.py` 并改写,建仓后不再同步。
改写点:`fit` 增加 `verbose` 与损失返回,便于观察码本坍缩;`codebook_usage` 为新增
(SIDA 把坍缩诊断放在 quality/ 里,本项目让 tokenizer 自己能报)。

结构:encoder(MLP) → 潜空间 z → L 级残差量化(每级一个大小为 K 的码本)→ decoder 重建,
用直通估计让梯度穿过量化。

两个开关:
- ``identity_encoder=True``:编解码取恒等,直接在原始 embedding 上量化,保住"头部 item
  本来分散"的可分性(否则 MLP 瓶颈会把头部也压塌)。此时 latent_dim 强制 = in_dim;
- ``kmeans_init=True``(在 fit 里):用数据残差采样初始化码本,显著减轻码本坍缩。
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(sizes: List[int]) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class RQVAE(nn.Module):
    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 16,
        codebook_size: int = 256,
        n_levels: int = 3,
        hidden: int = 64,
        commitment: float = 0.25,
        identity_encoder: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        # 参数初始化必须在建任何层之前 seed。此前 seed 只在 fit() 里设,而 encoder MLP /
        # codebooks 的随机权重是在这里(__init__)初始化的 —— 于是两次 RQVAE(...) 会拿到
        # 不同的初始权重,encoder(X) 输出不同,kmeans 冷启的种子点不同,最终码本不同。
        # 这正是"同 seed 却跑出不同码本"的真凶(不是 torch 原子加顺序 —— 那是 CUDA 归约的事,
        # 与 CPU 上的参数初始化无关)。见 tests/test_sid.py::test_rqvae_is_deterministic。
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        self.codebook_size = int(codebook_size)
        self.n_levels = int(n_levels)
        self.commitment = float(commitment)
        self.identity_encoder = bool(identity_encoder)
        if identity_encoder:
            latent_dim = in_dim
            self.encoder: nn.Module = nn.Identity()
            self.decoder: nn.Module = nn.Identity()
        else:
            self.encoder = _mlp([in_dim, hidden, latent_dim])
            self.decoder = _mlp([latent_dim, hidden, in_dim])
        self.latent_dim = int(latent_dim)
        self.codebooks = nn.ParameterList(
            [nn.Parameter(torch.randn(codebook_size, latent_dim) * 0.1) for _ in range(n_levels)]
        )

    def _quantize(self, z: torch.Tensor):
        """残差量化 z:(B, latent) -> (zq, codes[B, L])。"""
        residual = z
        zq = torch.zeros_like(z)
        codes = []
        for lvl in range(self.n_levels):
            cb = self.codebooks[lvl]              # (K, latent)
            idx = torch.cdist(residual, cb).argmin(dim=1)
            e = cb[idx]
            zq = zq + e
            residual = residual - e
            codes.append(idx)
        return zq, torch.stack(codes, dim=1)

    @torch.no_grad()
    def _init_codebooks_from_data(self, z: torch.Tensor) -> None:
        """用数据残差采样初始化各级码本(残差式 k-means 冷启,抗坍缩)。"""
        residual = z.clone()
        n = residual.shape[0]
        for lvl in range(self.n_levels):
            k = self.codebook_size
            picks = residual[torch.randperm(n, device=residual.device)[:k]]
            if picks.shape[0] < k:  # item 太少则补随机
                pad = torch.randn(k - picks.shape[0], self.latent_dim, device=residual.device) * 0.1
                picks = torch.cat([picks, pad], dim=0)
            self.codebooks[lvl].data = picks.clone()
            residual = residual - self.codebooks[lvl][torch.cdist(residual, self.codebooks[lvl]).argmin(dim=1)]

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        zq, codes = self._quantize(z)
        zq_st = z + (zq - z).detach()             # 直通估计
        xhat = self.decoder(zq_st)
        recon = F.mse_loss(xhat, x)
        codebook = F.mse_loss(zq, z.detach())
        commit = F.mse_loss(z, zq.detach())
        loss = recon + codebook + self.commitment * commit
        return loss, codes

    def fit(
        self,
        embeddings: np.ndarray,
        epochs: int = 50,
        lr: float = 1e-2,
        batch_size: int = 1024,
        device: str = "cpu",
        seed: int = 42,
        kmeans_init: bool = True,
        verbose: bool = False,
    ) -> "RQVAE":
        torch.manual_seed(seed)
        dev = torch.device(device)
        self.to(dev)
        X = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32, device=dev)
        if kmeans_init:
            with torch.no_grad():
                self._init_codebooks_from_data(self.encoder(X))
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        n = X.shape[0]
        for ep in range(epochs):
            self.train()
            perm = torch.randperm(n, device=dev)
            total = 0.0
            for i in range(0, n, batch_size):
                xb = X[perm[i : i + batch_size]]
                opt.zero_grad()
                loss, _ = self(xb)
                loss.backward()
                opt.step()
                total += float(loss.item()) * xb.shape[0]
            if verbose:
                print(f"[rqvae] epoch {ep + 1}/{epochs} loss={total / max(n, 1):.6f}")
        return self

    @torch.no_grad()
    def assign_ids(self, embeddings: np.ndarray, device: str = "cpu") -> np.ndarray:
        """把 item embedding 编成 (n_items, n_levels) 的 SID code。"""
        self.eval()
        dev = torch.device(device)
        X = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32, device=dev)
        _, codes = self._quantize(self.encoder(X))
        return codes.cpu().numpy().astype(np.int64)

    @torch.no_grad()
    def codebook_usage(self, sid_codes: np.ndarray) -> List[float]:
        """各级码本的实际使用率(被用到的码数 / 码本大小)。

        坍缩的直接信号:某级使用率远低于 1.0 说明该级大部分码从未被选中,
        名义 codebook_size 是虚的,真实容量小得多。
        """
        codes = np.asarray(sid_codes, dtype=np.int64)
        return [
            float(len(np.unique(codes[:, lvl])) / self.codebook_size)
            for lvl in range(self.n_levels)
        ]
