"""SID 层测试:trie 约束、resolver 不作弊、配置注册表、RQ-VAE 可复现。"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from hybrid_rec.data import build_sequence_dataset, prepare_amazon
from hybrid_rec.retrieval import GenerativeConfig, GenerativeRetriever
from hybrid_rec.config import available_configs, load_sid_config
from hybrid_rec.sid import RQVAE, SIDResolver, SIDTrie
from hybrid_rec.sid.resolver import UNRESOLVED


# --- RQ-VAE 可复现(A/B 对照的地基)-----------------------------------------


def _small_emb(n=400, d=32, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(n, d)).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def test_rqvae_is_deterministic():
    """同 seed 同输入,RQVAE 两次必出同一码本 —— 否则一切 A/B 对照的差异里都混着随机波动。

    非确定性曾有两个来源:①__init__ 参数初始化未 seed(encoder MLP/codebooks 在构造时
    用全局 RNG);②CPU 多线程浮点归约顺序。①已由 __init__ 里的 seed 修复;②在这里强制
    单线程隔离,以断言 ①的修复确实生效。这条测试就是当初那个"同 seed 跑出不同码本"bug 的墓碑。
    """
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        emb = _small_emb()

        def run():
            rq = RQVAE(in_dim=32, latent_dim=16, codebook_size=64, n_levels=3, identity_encoder=False)
            rq.fit(emb, epochs=8, seed=42)
            return rq.assign_ids(emb)

        a, b = run(), run()
        assert np.array_equal(a, b), "同 seed 同输入必须出同一码本"
    finally:
        torch.set_num_threads(old)


def test_rqvae_init_seed_actually_matters():
    """不同 __init__ seed 应产生不同码本 —— 否则 seed 参数是摆设,'修复'只是碰巧一致。"""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        emb = _small_emb()

        def run(init_seed):
            rq = RQVAE(in_dim=32, latent_dim=16, codebook_size=64, n_levels=3,
                       identity_encoder=False, seed=init_seed)
            rq.fit(emb, epochs=8, seed=42)      # 训练 seed 固定,只变初始化 seed
            return rq.assign_ids(emb)

        assert not np.array_equal(run(1), run(2)), \
            "不同初始化 seed 却出同一码本 —— seed 没有真正作用于参数初始化"
    finally:
        torch.set_num_threads(old)


# --- trie ------------------------------------------------------------------


def test_trie_next_codes_and_legality():
    trie = SIDTrie(np.array([[1, 2, 3], [1, 5, 6]]))
    assert sorted(trie.next_codes(())) == [1]
    assert sorted(trie.next_codes((1,))) == [2, 5]
    assert trie.next_codes((9,)) == frozenset()
    assert trie.is_legal((1, 2, 3)) and not trie.is_legal((1, 2, 6))
    assert trie.n_legal == 2


def test_trie_dedupes_collisions():
    """碰撞的 item 共享 SID,trie 只记一次 —— 它只回答哪些 SID 合法。"""
    trie = SIDTrie(np.array([[1, 2], [1, 2], [3, 4]]))
    assert trie.n_legal == 2


def test_trie_rejects_empty_catalog():
    with pytest.raises(ValueError, match="目录为空"):
        SIDTrie(np.zeros((0, 3), dtype=np.int64))


# --- 约束解码(核心断言与其反证)-------------------------------------------


@pytest.fixture(scope="module")
def gen_world():
    prep = prepare_amazon(source="fixture", n_items=40, n_users=30, interactions_per_user=10, dim=16, seed=0)
    train = build_sequence_dataset(prep.interactions, prep.split["train"], history_len=3)
    rq = RQVAE(in_dim=16, latent_dim=8, codebook_size=32, n_levels=3)
    rq.fit(prep.embeddings, epochs=5, seed=0)
    sid_codes = rq.assign_ids(prep.embeddings)
    resolver = SIDResolver(sid_codes, popularity=prep.popularity, strategy="popularity", seed=0)
    cfg = dict(codebook_size=32, n_levels=3, epochs=3, beam_width=8, seed=0)
    return prep, train, sid_codes, resolver, cfg


def test_constrained_decoding_all_candidates_legal(gen_world):
    """核心断言:约束后每个候选 SID 必属合法目录。"""
    prep, train, sid_codes, resolver, cfg = gen_world
    gen = GenerativeRetriever(sid_codes, resolver, GenerativeConfig(**cfg), constrained=True)
    gen.fit(train.history, train.target)

    sids = gen._generate_sids(train.history[:20], beam_width=8)
    assert any(len(c) > 0 for c in sids), "解码应产出候选,否则下面的断言会空过"
    for cands in sids:
        for sid in cands:
            assert gen.trie.is_legal(sid), f"约束解码产出了非法 SID: {sid}"

    r = gen.retrieve(train.history[:20], k=5)
    assert r.diagnostics["illegal_sid_rate"] == 0.0
    assert r.diagnostics["constrained_decoding"] is True


def test_unconstrained_decoding_does_leak_illegal_sids(gen_world):
    """反证:无约束确实泄漏非法 SID。

    没有这条,上面那条可能只是因为场景太弱而空过 —— 一个永远为真的断言证明不了任何事。
    """
    prep, train, sid_codes, resolver, cfg = gen_world
    gen = GenerativeRetriever(sid_codes, resolver, GenerativeConfig(**cfg), constrained=False)
    gen.fit(train.history, train.target)

    r = gen.retrieve(train.history[:20], k=5)
    # 解码空间 32^3≈3.3e4,合法 SID ≤40 → 无约束必然大量泄漏
    assert r.diagnostics["illegal_sid_rate"] > 0.0, "无约束解码竟未泄漏非法 SID,场景需加强"
    assert r.diagnostics["constrained_decoding"] is False


# --- resolver(防作弊)-----------------------------------------------------


def test_resolver_signature_rejects_target():
    """协议层排除作弊:resolve 不接受 target/label,拿不到答案就没法照答案挑。"""
    params = set(inspect.signature(SIDResolver.resolve).parameters)
    assert not (params & {"target", "label", "y", "truth", "gold"}), \
        f"resolver 不得接收 target,当前参数:{params}"


def test_random_resolver_matches_one_over_g():
    """random 策略的期望命中概率必须是 1/g —— 碰撞代价的无偏估计。"""
    g = 4
    sid_codes = np.array([[0, 0]] * g + [[1, 1]], dtype=np.int64)   # 前 g 个 item 碰撞
    resolver = SIDResolver(sid_codes, strategy="random", seed=0)
    assert resolver.group_size((0, 0)) == g

    trials = 4000
    hits = sum(1 for _ in range(trials) if resolver.resolve((0, 0)) == 0)
    assert abs(hits / trials - 1.0 / g) < 0.03, f"期望 {1/g},实测 {hits/trials}"


def test_random_resolver_is_reproducible():
    sid_codes = np.array([[0, 0]] * 5 + [[1, 1]], dtype=np.int64)
    a = SIDResolver(sid_codes, strategy="random", seed=7)
    b = SIDResolver(sid_codes, strategy="random", seed=7)
    assert [a.resolve((0, 0)) for _ in range(50)] == [b.resolve((0, 0)) for _ in range(50)]


def test_popularity_resolver_picks_hottest():
    sid_codes = np.array([[0, 0], [0, 0], [0, 0]], dtype=np.int64)
    resolver = SIDResolver(sid_codes, popularity=np.array([1.0, 9.0, 5.0]), strategy="popularity")
    assert resolver.resolve((0, 0)) == 1


def test_strict_resolver_refuses_to_guess():
    """strict 是诊断模式:g>1 就不猜,给碰撞代价定上界。"""
    sid_codes = np.array([[0, 0], [0, 0], [1, 1]], dtype=np.int64)
    resolver = SIDResolver(sid_codes, strategy="strict")
    assert resolver.resolve((0, 0)) == UNRESOLVED
    assert resolver.resolve((1, 1)) == 2          # 唯一 SID 仍可解析


def test_resolver_unknown_sid_is_unresolved():
    resolver = SIDResolver(np.array([[0, 0]]), strategy="random", seed=0)
    assert resolver.resolve((9, 9)) == UNRESOLVED


def test_popularity_strategy_requires_popularity():
    with pytest.raises(ValueError, match="必须提供 popularity"):
        SIDResolver(np.array([[0, 0]]), strategy="popularity")


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError, match="未知 strategy"):
        SIDResolver(np.array([[0, 0]]), strategy="magic")


# --- 配置注册表 -------------------------------------------------------------


def test_ab_configs_exist_and_are_paired():
    """少于两个配置就没有对照,'离线指标能筛配置'是空口。"""
    names = available_configs()
    assert "sid_a" in names and "sid_b" in names
    verdicts = {load_sid_config(n).sida_verdict for n in ("sid_a", "sid_b")}
    assert verdicts == {"good", "bad"}, "A/B 必须一好一坏,否则没有对照"


def test_config_declares_verdict_basis():
    cfg = load_sid_config("sid_a")
    assert cfg.verdict_basis.strip(), "预判必须说明依据,否则无从证伪"
    assert cfg.rqvae["codebook_size"] == 256


def test_unknown_config_errors_with_available_names():
    """静默回退到默认值是最坏的失败:实验照跑,但跑的不是你以为的配置。"""
    with pytest.raises(FileNotFoundError, match="可用配置"):
        load_sid_config("no_such_config")


def test_generative_config_aligns_with_rqvae():
    """生成器 vocab 必须跟着 RQ-VAE 的码本走,不能让调用方手抄。"""
    cfg = load_sid_config("sid_b")
    gc = cfg.generative_config()
    assert gc.codebook_size == cfg.rqvae["codebook_size"] == 32
    assert gc.n_levels == cfg.rqvae["n_levels"] == 3
