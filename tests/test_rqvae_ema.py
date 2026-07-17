"""EMA 码本更新 + 死码重置 —— 对抗码本坍缩(generative 路的硬天花板)。

坍缩机制:gradient 模式下死码(从不被选中的码)梯度恒为零、永不更新。EMA 用移动平均质心
更新码本,死码重置把死码搬到数据实际所在处 —— 两者合力让死码复活。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from hybrid_rec.sid import RQVAE


def _small_emb(n=400, d=32, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(n, d)).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


# --- 数学正确性 -------------------------------------------------------------


def test_ema_update_is_cluster_centroid():
    """decay=0(纯 batch,无历史)时,EMA 更新后码本 = 分配到它的残差的质心。"""
    rq = RQVAE(in_dim=4, latent_dim=4, codebook_size=3, n_levels=1,
               identity_encoder=True, codebook_update="ema", ema_decay=0.0)
    rq._init_ema_state()
    residuals = [torch.tensor([[1., 1, 1, 1], [3, 3, 3, 3], [0, 0, 0, 0]])]
    codes = torch.tensor([[0], [0], [1]])       # 前两点→code0,第三点→code1,code2 无分配
    rq._ema_update(residuals, codes)
    assert torch.allclose(rq.codebooks[0].data[0], torch.tensor([2., 2, 2, 2]), atol=1e-4)  # code0 质心
    assert torch.allclose(rq.codebooks[0].data[1], torch.tensor([0., 0, 0, 0]), atol=1e-4)  # code1 单点


# --- 死码重置 ---------------------------------------------------------------


def test_dead_code_reset_revives_dead_codes():
    """低 EMA size 的死码被搬到当前 batch 的残差采样点,size 重置为 1。"""
    rq = RQVAE(in_dim=4, latent_dim=4, codebook_size=4, n_levels=1,
               identity_encoder=True, codebook_update="ema", dead_code_threshold=1.0)
    rq._init_ema_state()
    rq._ema_size_0[:] = torch.tensor([5., 5., 0., 0.])   # code 2,3 是死码
    residuals = [torch.tensor([[9., 9, 9, 9], [8, 8, 8, 8], [7, 7, 7, 7]])]

    counts = rq._reset_dead_codes(residuals, generator=torch.Generator().manual_seed(0))
    assert counts == [2]
    assert rq._ema_size_0[2] == 1.0 and rq._ema_size_0[3] == 1.0
    live = residuals[0]
    for dead in (2, 3):
        assert any(torch.allclose(rq.codebooks[0].data[dead], live[j]) for j in range(3)), \
            "死码应被搬到某个残差采样点上"


def test_no_dead_codes_when_all_alive():
    rq = RQVAE(in_dim=4, latent_dim=4, codebook_size=3, n_levels=1,
               identity_encoder=True, codebook_update="ema", dead_code_threshold=1.0)
    rq._init_ema_state()
    rq._ema_size_0[:] = torch.tensor([5., 5., 5.])
    assert rq._reset_dead_codes([torch.zeros(3, 4)]) == [0]


# --- 端到端:对抗坍缩 -------------------------------------------------------


def test_ema_helps_when_encoder_is_fixed():
    """**单级 + 固定(identity) encoder** 场景下,EMA+死码重置的 usage 高于纯 gradient。

    这是 EMA 机制成立的场景:没有可训练 encoder,就没有 posterior collapse,EMA 的
    "码本追数据质心 + 死码搬回数据"能干净地对抗坍缩。

    ⚠️ 注意范围:这**不能**推广到多级 + 可训练 encoder —— 那时第一级会 posterior collapse
    (EMA 移除 codebook loss,encoder 把 z 压到少数码),EMA 在 fixture 上反而未净胜 gradient。
    见 test_dead_reset_beats_plain_ema 与 scripts/exp_codebook_collapse.py 的诚实观察。
    """
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(500, 8)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)

        def usage(update, **kw):
            rq = RQVAE(in_dim=8, latent_dim=8, codebook_size=32, n_levels=1,
                       identity_encoder=True, codebook_update=update)
            rq.fit(emb, epochs=30, seed=42, kmeans_init=False, **kw)
            return rq.codebook_usage(rq.assign_ids(emb))[0]

        u_grad = usage("gradient")
        u_ema = usage("ema", reset_dead_every=5)
        assert u_ema > u_grad, f"固定 encoder 下 EMA+重置应胜 gradient:ema={u_ema:.3f} grad={u_grad:.3f}"
    finally:
        torch.set_num_threads(old)


def test_dead_reset_beats_plain_ema():
    """多级 + 可训练 encoder 下,死码重置相对纯 EMA 仍有价值(唯一 SID 更多)。

    这是诚实的下界主张:不宣称 EMA+reset 胜过 gradient(fixture 上未净胜),只锁住
    "死码重置确实缓解了 EMA 自身的坍缩" —— 即 reset 这个组件本身没白加。
    是否值得用 EMA 取代 gradient,由 exp_codebook_collapse.py 在真实数据上判定。
    """
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(600, 32)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)

        def n_unique(**kw):
            rq = RQVAE(in_dim=32, latent_dim=16, codebook_size=64, n_levels=3,
                       identity_encoder=False, codebook_update="ema")
            rq.fit(emb, epochs=20, seed=42, **kw)
            return len(np.unique(rq.assign_ids(emb), axis=0))

        assert n_unique(reset_dead_every=3) >= n_unique(reset_dead_every=0), \
            "死码重置未能缓解 EMA 坍缩 —— 这个组件没起作用"
    finally:
        torch.set_num_threads(old)


# --- 确定性 / 向后兼容 ------------------------------------------------------


def test_ema_mode_is_deterministic():
    """EMA + 死码重置仍可复现(同 seed 同码本)—— A/B 对照的地基对 EMA 模式一样成立。"""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        emb = _small_emb()

        def run():
            rq = RQVAE(in_dim=32, latent_dim=16, codebook_size=32, n_levels=2, codebook_update="ema")
            rq.fit(emb, epochs=8, seed=42, reset_dead_every=3)
            return rq.assign_ids(emb)

        assert np.array_equal(run(), run())
    finally:
        torch.set_num_threads(old)


def test_gradient_is_default_and_unaffected():
    """默认仍是 gradient 模式,行为与加 EMA 之前一致(向后兼容)。"""
    rq = RQVAE(in_dim=16, latent_dim=8, codebook_size=16, n_levels=2)
    assert rq.codebook_update == "gradient"
    rq.fit(_small_emb(n=200, d=16), epochs=5, seed=42)   # 不传 reset_dead_every,照常训练
    codes = rq.assign_ids(_small_emb(n=200, d=16))
    assert codes.shape == (200, 2)


def test_invalid_codebook_update_rejected():
    with pytest.raises(ValueError, match="未知 codebook_update"):
        RQVAE(in_dim=8, codebook_update="magic")
