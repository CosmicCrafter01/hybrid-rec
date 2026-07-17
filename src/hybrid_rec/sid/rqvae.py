"""RQ-VAE:多级残差向量量化,把 item 内容 embedding 编成多级语义 ID。

来源:抄自 rokyky/semantic-id-audit 的 `sida/tokenizer/rqvae.py` 并改写,建仓后不再同步。
改写点:`fit` 增加 `verbose` 与损失返回;`codebook_usage` 新增;**EMA 码本更新 + 死码重置**新增
(见下),用于对抗真实数据上观测到的严重码本坍缩(usage 8~16%、碰撞率 86%)。

结构:encoder(MLP) → 潜空间 z → L 级残差量化(每级一个大小为 K 的码本)→ decoder 重建,
用直通估计让梯度穿过量化。

码本坍缩与两种更新方式
----------------------
坍缩 = 大量码本向量从不被选中(死码)。真实数据实测:sid_a 三级 usage 仅 8~16%,
12101 个 item 只产生 3731 个唯一 SID,碰撞率 0.86 —— 这是 generative 路的硬天花板
(诊断:sid_recall × resolver_precision 拆解见 GenerativeRetriever.diagnose)。

- ``codebook_update="gradient"``(默认,向后兼容):码本靠 codebook loss 的梯度更新。
  **死码梯度恒为零、永不更新** —— 这正是坍缩自我固化的机制;
- ``codebook_update="ema"``:码本靠 EMA 更新(VQ-VAE v2 风格),码本向量 = 被分配到它的
  编码器输出的指数移动平均质心。配合 ``fit(reset_dead_every=K)`` 的**死码重置**
  (把长期不被选中的码重新初始化为当前残差采样),让死码有机会复活。

  **⚠️ 已知局限(fixture 实测,勿当已解决)**:EMA 移除了 codebook loss,配合可训练 encoder,
  在多级残差的**第一级**易 posterior collapse —— encoder 把 z 压到少数码,L0 usage 坍到近 0。
  死码重置(``reset_dead_every`` 配 ``dead_code_threshold≈1``)能部分救回 L0,但在**无结构数据**
  (随机高斯 fixture)上 EMA+reset 也只**打平** gradient、未净胜。EMA 是否对真实(有语义结构的)
  embedding 有效,**必须在 Amazon Beauty 上用 `scripts/exp_codebook_collapse.py` 判定** ——
  fixture 是 EMA 的最坏情况,不承载结论。默认仍是 gradient,EMA 是实验性 opt-in。

两个原有开关:
- ``identity_encoder=True``:编解码取恒等,直接在原始 embedding 上量化;
- ``kmeans_init=True``(在 fit 里):用数据残差采样初始化码本,减轻坍缩。
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODEBOOK_UPDATES = ("gradient", "ema")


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
        codebook_update: str = "gradient",
        ema_decay: float = 0.99,
        ema_eps: float = 1e-5,
        dead_code_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        # 参数初始化必须在建任何层之前 seed。此前 seed 只在 fit() 里设,而 encoder MLP /
        # codebooks 的随机权重是在这里(__init__)初始化的 —— 于是两次 RQVAE(...) 会拿到
        # 不同的初始权重,encoder(X) 输出不同,kmeans 冷启的种子点不同,最终码本不同。
        # 这正是"同 seed 却跑出不同码本"的真凶。见 tests/test_sid.py::test_rqvae_is_deterministic。
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        if codebook_update not in CODEBOOK_UPDATES:
            raise ValueError(f"未知 codebook_update: {codebook_update!r}。可用:{CODEBOOK_UPDATES}")
        self.codebook_size = int(codebook_size)
        self.n_levels = int(n_levels)
        self.commitment = float(commitment)
        self.identity_encoder = bool(identity_encoder)
        self.codebook_update = str(codebook_update)
        self.ema_decay = float(ema_decay)
        self.ema_eps = float(ema_eps)
        self.dead_code_threshold = float(dead_code_threshold)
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
        # EMA 统计(每级 cluster size N 与加权和 m)。用 buffer 随 to(device)/state_dict 走。
        # gradient 模式不用它们,占用小。EMA 模式在 fit 开头(kmeans 之后)重新初始化。
        for lvl in range(n_levels):
            self.register_buffer(f"_ema_size_{lvl}", torch.ones(codebook_size))
            self.register_buffer(f"_ema_sum_{lvl}", self.codebooks[lvl].data.clone())

    # -- 量化 ---------------------------------------------------------------

    def _quantize(self, z: torch.Tensor, return_residuals: bool = False):
        """残差量化 z:(B, latent) -> (zq, codes[B, L])。

        return_residuals=True 时额外返回每级的**输入残差**(EMA 更新需要它 —— 每级码本
        逼近的是分配到它的该级残差的质心)。
        """
        residual = z
        zq = torch.zeros_like(z)
        codes = []
        residuals: List[torch.Tensor] = []
        for lvl in range(self.n_levels):
            if return_residuals:
                residuals.append(residual)
            cb = self.codebooks[lvl]              # (K, latent)
            idx = torch.cdist(residual, cb).argmin(dim=1)
            e = cb[idx]
            zq = zq + e
            residual = residual - e
            codes.append(idx)
        codes_t = torch.stack(codes, dim=1)
        if return_residuals:
            return zq, codes_t, residuals
        return zq, codes_t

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

    # -- EMA 码本更新 + 死码重置 --------------------------------------------

    @torch.no_grad()
    def _init_ema_state(self) -> None:
        """EMA 统计与当前码本对齐:size=1, sum=codebook → codebook = sum/size 一致。"""
        for lvl in range(self.n_levels):
            getattr(self, f"_ema_size_{lvl}").fill_(1.0)
            getattr(self, f"_ema_sum_{lvl}").copy_(self.codebooks[lvl].data)

    @torch.no_grad()
    def _ema_update(self, residuals: List[torch.Tensor], codes: torch.Tensor) -> None:
        """用一个 batch 的分配更新各级 EMA 统计与码本(码本 = 分配到它的残差的 EMA 质心)。"""
        for lvl in range(self.n_levels):
            z_l = residuals[lvl]                                  # (B, D)
            onehot = F.one_hot(codes[:, lvl], self.codebook_size).to(z_l.dtype)   # (B, K)
            n_batch = onehot.sum(0)                               # (K,)
            m_batch = onehot.t() @ z_l                            # (K, D)
            size = getattr(self, f"_ema_size_{lvl}")
            summ = getattr(self, f"_ema_sum_{lvl}")
            size.mul_(self.ema_decay).add_(n_batch, alpha=1.0 - self.ema_decay)
            summ.mul_(self.ema_decay).add_(m_batch, alpha=1.0 - self.ema_decay)
            # Laplace 平滑,避免除以趋零的 size(死码)
            n = size.sum()
            smoothed = (size + self.ema_eps) / (n + self.codebook_size * self.ema_eps) * n
            self.codebooks[lvl].data = summ / smoothed.unsqueeze(1)

    @torch.no_grad()
    def _reset_dead_codes(self, residuals: List[torch.Tensor], generator: Optional[torch.Generator] = None) -> List[int]:
        """把 EMA cluster size 低于阈值的死码,重置为当前 batch 该级残差的采样点。

        死码是坍缩的实体:它们从不被选中,梯度模式下永远不更新。把它们搬到数据实际所在的
        地方(高残差区),给它们重新被选中的机会。返回每级重置的码数。
        """
        reset_counts: List[int] = []
        for lvl in range(self.n_levels):
            size = getattr(self, f"_ema_size_{lvl}")
            dead = size < self.dead_code_threshold
            n_dead = int(dead.sum().item())
            reset_counts.append(n_dead)
            if n_dead == 0:
                continue
            z_l = residuals[lvl]                                  # (B, D)
            b = z_l.shape[0]
            pick = torch.randint(0, b, (n_dead,), device=z_l.device, generator=generator)
            new_vecs = z_l[pick]
            self.codebooks[lvl].data[dead] = new_vecs
            getattr(self, f"_ema_sum_{lvl}")[dead] = new_vecs        # sum 与 size=1 一致
            size[dead] = 1.0
        return reset_counts

    # -- 前向 / 训练 --------------------------------------------------------

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        zq, codes = self._quantize(z)
        zq_st = z + (zq - z).detach()             # 直通估计
        xhat = self.decoder(zq_st)
        recon = F.mse_loss(xhat, x)
        commit = F.mse_loss(z, zq.detach())
        if self.codebook_update == "ema":
            # 码本靠 EMA 更新,不靠梯度 —— 不加 codebook loss(否则梯度与 EMA 打架)
            loss = recon + self.commitment * commit
        else:
            codebook = F.mse_loss(zq, z.detach())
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
        reset_dead_every: int = 0,
        verbose: bool = False,
    ) -> "RQVAE":
        """训练。``reset_dead_every>0`` 且 EMA 模式时,每该步数重置一次死码。"""
        torch.manual_seed(seed)
        dev = torch.device(device)
        self.to(dev)
        X = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32, device=dev)
        if kmeans_init:
            with torch.no_grad():
                self._init_codebooks_from_data(self.encoder(X))

        ema = self.codebook_update == "ema"
        if ema:
            # 码本不吃梯度,靠 EMA;requires_grad=False 让 Adam 不动它
            for cb in self.codebooks:
                cb.requires_grad_(False)
            self._init_ema_state()
        else:
            for cb in self.codebooks:
                cb.requires_grad_(True)

        grad_params = [p for p in self.parameters() if p.requires_grad]
        opt = torch.optim.Adam(grad_params, lr=lr) if grad_params else None
        g = torch.Generator(device="cpu").manual_seed(seed)     # 死码重置采样用,保证可复现
        n = X.shape[0]
        step = 0
        for ep in range(epochs):
            self.train()
            perm = torch.randperm(n, device=dev)
            total = 0.0
            for i in range(0, n, batch_size):
                xb = X[perm[i : i + batch_size]]
                if opt is not None:
                    opt.zero_grad()
                loss, _ = self(xb)
                if opt is not None:
                    loss.backward()
                    opt.step()
                total += float(loss.item()) * xb.shape[0]

                if ema:
                    # 用更新后的 encoder 重新量化,拿每级残差更新 EMA(no_grad,不纠缠计算图)
                    with torch.no_grad():
                        _, codes, residuals = self._quantize(self.encoder(xb), return_residuals=True)
                        self._ema_update(residuals, codes)
                        if reset_dead_every and step % reset_dead_every == 0:
                            self._reset_dead_codes(residuals, generator=g)
                step += 1
            if verbose:
                print(f"[rqvae] epoch {ep + 1}/{epochs} loss={total / max(n, 1):.6f}")
        return self

    # -- 推理 / 诊断 --------------------------------------------------------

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
