"""生成式召回:自回归生成语义 ID,trie 约束解码,再解析到 item。

来源:history encoder 与 GRU 解码器抄自 rokyky/semantic-id-audit 的 `sida/models/retriever.py`
并**实质改写**,建仓后不再同步。

改写点(三处,都是契约逼出来的)
--------------------------------
1. **进 item 出 item**。SIDA 的 generate 进 SID 序列、出 SID 候选,因为它只关心生成器
   能否念出 SID。本项目的 Retriever 契约要求两路在 item 上可比,所以这里入口把 item id
   查表成 SID(`sid_codes[item_ids]`),出口把 SID 经 resolver 解析回 item;
2. **trie 约束是默认,不是选项**。SIDA 的 `trie=None` 保留无约束是为了向后兼容既有实验;
   新仓库没有历史包袱,约束即默认。`constrained=False` 仅作诊断出口保留;
3. **illegal_sid_rate 进 diagnostics 而非返回值主体**。契约不读诊断量 —— 诊断不该
   有机会悄悄影响排序。

关于 trie 与 backbone
---------------------
这里的 backbone 是 GRU,不是 T5。形状上它已经是 TIGER 的形状(encoder-decoder + 逐 level
自回归生成 SID),所以 backbone 不是瓶颈 —— 无约束解码才是。是否需要换 T5,取决于 trie
约束下 Recall 的实测量级,那是经验问题,不在本变更内决定。

因此本模块**不叫也不得被称作 "TIGER 复现"**。它是 TIGER-style:RQ-VAE 语义 ID +
自回归生成 + trie 约束 beam search。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from hybrid_rec.retrieval.base import PAD_ITEM, RetrievalResult, Retriever, pad_to_k
from hybrid_rec.sid.resolver import UNRESOLVED, SIDResolver
from hybrid_rec.sid.trie import SIDTrie

# token 空间:0=PAD, 1=BOS, 2=EOS,之后是 code(code c → token c + NUM_SPECIAL_TOKENS)
SPECIAL_PAD, SPECIAL_BOS, SPECIAL_EOS = 0, 1, 2
NUM_SPECIAL_TOKENS = 3


def code_to_token(code: int) -> int:
    return int(code) + NUM_SPECIAL_TOKENS


def token_to_code(token: int) -> int:
    return int(token) - NUM_SPECIAL_TOKENS


@dataclass
class GenerativeConfig:
    codebook_size: int = 256
    n_levels: int = 3
    embed_dim: int = 64
    hidden_dim: int = 128
    n_layers: int = 2
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 256
    beam_width: int = 10
    seed: int = 0
    device: str = "cpu"

    @property
    def vocab_size(self) -> int:
        return self.codebook_size + NUM_SPECIAL_TOKENS


class _Decoder(nn.Module):
    def __init__(self, cfg: GenerativeConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.rnn = nn.GRU(cfg.embed_dim, cfg.hidden_dim, num_layers=cfg.n_layers, batch_first=True)
        self.out = nn.Linear(cfg.hidden_dim, cfg.vocab_size)


class _Model(nn.Module):
    def __init__(self, cfg: GenerativeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.code_embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.level_embed = nn.Embedding(cfg.n_levels, cfg.embed_dim)
        self.item_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        self.history_rnn = nn.GRU(cfg.embed_dim, cfg.hidden_dim, batch_first=True)
        self.decoder = _Decoder(cfg)

    def encode_history(self, hist_sids: torch.Tensor) -> torch.Tensor:
        """hist_sids: (B, L_hist, n_levels) raw code → context (B, hidden)。"""
        b, lh, lv = hist_sids.shape
        tokens = hist_sids + NUM_SPECIAL_TOKENS
        code_e = self.code_embed(tokens)                                   # (B, Lh, Lv, E)
        levels = torch.arange(lv, device=hist_sids.device)
        code_e = code_e + self.level_embed(levels)[None, None, :, :]
        item_e = self.item_proj(code_e).mean(dim=2)                        # (B, Lh, E) 沿 level 取均值
        _, h = self.history_rnn(item_e)
        return h[-1]                                                       # (B, hidden)


class GenerativeRetriever(Retriever):
    """SID 自回归生成 + trie 约束解码 + resolver 解析到 item。

    参数
    ----------
    sid_codes : (n_items, n_levels) 每个 item 的 SID(由 RQ-VAE 产出)
    resolver : SID → item 的解析器。契约要求它看不到 target
    constrained : 是否 trie 约束解码。默认 True;False 仅供诊断
        (回答"无约束会烂成什么样"),**不是线上选项**
    exclude_history : 是否排除历史已购。必须与 dense 一路取值一致,否则两路不可比
    """

    def __init__(
        self,
        sid_codes: np.ndarray,
        resolver: SIDResolver,
        config: Optional[GenerativeConfig] = None,
        constrained: bool = True,
        exclude_history: bool = False,
    ) -> None:
        self.sid_codes = np.asarray(sid_codes, dtype=np.int64)
        if self.sid_codes.ndim != 2:
            raise ValueError(f"sid_codes 必须为二维,实际 ndim={self.sid_codes.ndim}")
        self.cfg = config or GenerativeConfig()
        if self.sid_codes.shape[1] != self.cfg.n_levels:
            raise ValueError(
                f"sid_codes 的 n_levels={self.sid_codes.shape[1]} 与 config.n_levels="
                f"{self.cfg.n_levels} 不一致"
            )
        max_code = int(self.sid_codes.max()) if self.sid_codes.size else 0
        if max_code >= self.cfg.codebook_size:
            raise ValueError(
                f"sid_codes 含超出码本的码 {max_code} >= codebook_size={self.cfg.codebook_size}"
            )
        self.resolver = resolver
        self.constrained = bool(constrained)
        self.exclude_history = bool(exclude_history)
        self.trie = SIDTrie(self.sid_codes)
        torch.manual_seed(self.cfg.seed)
        self.model = _Model(self.cfg)

    @property
    def name(self) -> str:
        return "generative" if self.constrained else "generative_unconstrained"

    def _histories_to_sids(self, histories: np.ndarray) -> np.ndarray:
        """(N, L_hist) item id → (N, L_hist, n_levels) SID。SID 是内部表示,只在这里出现。"""
        return self.sid_codes[np.asarray(histories, dtype=np.int64)]

    def fit(self, histories: np.ndarray, targets: np.ndarray) -> "GenerativeRetriever":
        """teacher forcing 训练:给定历史,逐 level 预测 target 的 SID code。"""
        dev = torch.device(self.cfg.device)
        self.model.to(dev).train()
        hist_sids = torch.as_tensor(self._histories_to_sids(histories), dtype=torch.long, device=dev)
        tgt_sids = torch.as_tensor(
            self.sid_codes[np.asarray(targets, dtype=np.int64)], dtype=torch.long, device=dev
        )
        n = hist_sids.shape[0]
        if n == 0:
            raise ValueError("训练集为空,无法拟合 GenerativeRetriever")

        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        lossf = nn.CrossEntropyLoss()
        g = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        L = self.cfg.n_levels
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(n, generator=g).to(dev)
            for i in range(0, n, self.cfg.batch_size):
                idx = perm[i : i + self.cfg.batch_size]
                ctx = self.model.encode_history(hist_sids[idx])            # (B, hidden)
                h0 = torch.tanh(ctx).unsqueeze(0).expand(self.cfg.n_layers, -1, -1).contiguous()
                # decoder 输入 = [BOS, code_0, ..., code_{L-2}];标签 = [code_0, ..., code_{L-1}]
                tgt_tok = tgt_sids[idx] + NUM_SPECIAL_TOKENS              # (B, L)
                bos = torch.full((idx.numel(), 1), SPECIAL_BOS, dtype=torch.long, device=dev)
                dec_in = torch.cat([bos, tgt_tok[:, : L - 1]], dim=1)     # (B, L)
                emb = self.model.decoder.embed(dec_in)
                o, _ = self.model.decoder.rnn(emb, h0)
                logits = self.model.decoder.out(o)                         # (B, L, vocab)
                loss = lossf(logits.reshape(-1, self.cfg.vocab_size), tgt_tok.reshape(-1))
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def _generate_sids(self, histories: np.ndarray, beam_width: int) -> List[List[Tuple[int, ...]]]:
        """beam search 生成 SID 候选。约束模式下每个候选必属合法目录。"""
        dev = torch.device(self.cfg.device)
        self.model.to(dev).eval()
        hist_sids = torch.as_tensor(self._histories_to_sids(histories), dtype=torch.long, device=dev)
        ctx = self.model.encode_history(hist_sids)
        h_base = torch.tanh(ctx).unsqueeze(0).expand(self.cfg.n_layers, -1, -1).contiguous()
        L = self.cfg.n_levels
        out: List[List[Tuple[int, ...]]] = []

        for i in range(hist_sids.shape[0]):
            beams: List[Tuple[float, List[int], torch.Tensor]] = [
                (0.0, [SPECIAL_BOS], h_base[:, i : i + 1, :])
            ]
            for _ in range(L):
                new_beams: List[Tuple[float, List[int], torch.Tensor]] = []
                for log_prob, seq, hb in beams:
                    tok = torch.tensor([[seq[-1]]], dtype=torch.long, device=dev)
                    o, h_new = self.model.decoder.rnn(self.model.decoder.embed(tok), hb)
                    log_p = torch.log_softmax(self.model.decoder.out(o[:, -1, :]), dim=-1).squeeze(0)
                    log_p[:NUM_SPECIAL_TOKENS] = -float("inf")   # 固定长度 SID,不生成特殊 token

                    if self.constrained:
                        prefix = tuple(token_to_code(t) for t in seq[1:])
                        allowed = self.trie.next_codes(prefix)
                        if not allowed:
                            continue                              # 前缀无合法后继 → 丢弃该 beam
                        allowed_tok = torch.tensor(
                            [code_to_token(c) for c in sorted(allowed)],
                            dtype=torch.long, device=log_p.device,
                        )
                        masked = torch.full_like(log_p, -float("inf"))
                        masked[allowed_tok] = log_p[allowed_tok]
                        log_p = masked

                    # 只在有限(未被掩码)的位置取 topk,避免选出 -inf 的非法码
                    n_valid = int(torch.isfinite(log_p).sum().item())
                    if n_valid == 0:
                        continue
                    top_lp, top_idx = log_p.topk(min(beam_width, n_valid))
                    for j in range(top_idx.numel()):
                        new_beams.append(
                            (log_prob + float(top_lp[j].item()), seq + [int(top_idx[j].item())], h_new)
                        )
                new_beams.sort(key=lambda x: x[0], reverse=True)
                beams = new_beams[:beam_width]

            cands: List[Tuple[int, ...]] = []
            for _, seq, _ in beams:
                codes = tuple(token_to_code(t) for t in seq if t != SPECIAL_BOS)
                if len(codes) == L:
                    cands.append(codes)
            out.append(cands)
        return out

    @torch.no_grad()
    def retrieve(self, histories: np.ndarray, k: int = 10) -> RetrievalResult:
        hist = np.asarray(histories, dtype=np.int64)
        beam_width = max(k, self.cfg.beam_width)
        sid_cands = self._generate_sids(hist, beam_width=beam_width)

        # illegal_sid_rate 与 Recall 同口径:只看用于产出 top-k 的那批 SID。
        # 约束模式下理论恒为 0 —— 但仍然要测。一个恒为 0 的指标若某天不为 0,
        # 那正是最该被看见的时刻;SIDA 的 decoding_failure_rate 恒为 0 却无人怀疑,教训在此。
        illegal, considered = 0, 0

        all_items: List[List[int]] = []
        all_scores: List[List[float]] = []
        for row_i, cands in enumerate(sid_cands):
            topk_sids = cands[:k]
            considered += len(topk_sids)
            illegal += sum(1 for s in topk_sids if not self.trie.is_legal(s))

            seen_hist = set(int(x) for x in hist[row_i]) if self.exclude_history else set()
            row_hist = hist[row_i]                 # 传给 resolver(合法输入,非 target),cooccurrence 策略用
            items: List[int] = []
            scores: List[float] = []
            for rank, sid in enumerate(cands):
                item = self.resolver.resolve(sid, history=row_hist)
                if item == UNRESOLVED:
                    continue          # strict resolver 拒绝猜 / 非法 SID:该位作废,不补真 item
                if item in seen_hist:
                    continue
                items.append(int(item))
                # beam 已按 log-prob 降序,用负 rank 作分数保序。
                # 这不是概率,只是保序标量 —— 融合若要做概率加权,需在此改为真实 log-prob。
                scores.append(float(-rank))
                if len(items) >= k:
                    break
            items, scores = pad_to_k(items, scores, k)
            all_items.append(items)
            all_scores.append(scores)

        illegal_rate = float(illegal / considered) if considered > 0 else float("nan")
        return RetrievalResult(
            item_ids=np.asarray(all_items, dtype=np.int64),
            scores=np.asarray(all_scores, dtype=np.float64),
            diagnostics={
                "illegal_sid_rate": illegal_rate,
                "constrained_decoding": self.constrained,
                "resolver_strategy": self.resolver.strategy,
                "n_legal_sids": self.trie.n_legal,
                "exclude_history": self.exclude_history,
            },
        )

    @torch.no_grad()
    def diagnose(self, histories: np.ndarray, targets: np.ndarray, k: int = 10) -> dict:
        """诊断旁路 —— 拆解 generative 的 Recall 损失来自哪一环。

        **这不是契约方法。** `retrieve()` 永远不含 target;`diagnose()` 明确接受 target,
        只用于离线分析,绝不参与线上召回。resolver 本身仍看不到 target —— 这里是诊断层
        拿 resolver 的**输出**与 target 比对,而不是把 target 喂进 resolver。

        拆解逻辑:generative 的 item Recall 损失只可能来自两处 ——
        (a) 生成器没把 target 的 SID 生成出来;或 (b) 生成对了 SID,但 resolver 从该 SID 的
        碰撞组里挑错了 item。两者对应下面两个数,直接决定"修码本坍缩" vs "加强生成器"的方向:
        若 resolver_precision 是主瓶颈(碰撞率高时如此),主攻码本;若 sid_recall 才是瓶颈,
        才需要更大的生成器。

        返回
        ----
        - ``sid_recall_at_k``:target 的 SID 出现在 beam 前 k 个 SID 候选里的比例(生成器能力);
        - ``resolver_precision``:在 SID 命中的 query 里,resolver 挑对 target 的**条件**比例
          (碰撞的代价);SID 未命中的 query 不计入分母;
        - ``implied_item_recall`` = sid_recall × resolver_precision:应 ≈ 实际 item Recall@k,
          作自洽校验。因 item 去重 / exclude_history 口径,可能有微小差异 —— 差太多说明诊断或
          评测有 bug;
        - 支撑计数 ``n_queries`` / ``n_sid_hit``。
        """
        hist = np.asarray(histories, dtype=np.int64)
        tgt = np.asarray(targets, dtype=np.int64)
        if hist.shape[0] != tgt.shape[0]:
            raise ValueError(f"histories 与 targets 行数不一致:{hist.shape[0]} vs {tgt.shape[0]}")
        beam_width = max(k, self.cfg.beam_width)
        sid_cands = self._generate_sids(hist, beam_width=beam_width)
        self.resolver.reset()   # random 策略下保证诊断可复现;popularity 无随机性,reset 无副作用

        n = int(tgt.shape[0])
        sid_hits = 0
        resolver_correct = 0
        for i in range(n):
            t = int(tgt[i])
            target_sid = tuple(int(x) for x in self.sid_codes[t])
            if target_sid in sid_cands[i][:k]:
                sid_hits += 1
                # resolver 看不到 target:它按策略(可用 history)从组里挑,我们拿它挑的和 target 比。
                # history 必须传 —— 否则 cooccurrence 策略拿不到历史、退回 popularity,测不出它的效果。
                if self.resolver.resolve(target_sid, history=hist[i]) == t:
                    resolver_correct += 1

        sid_recall = sid_hits / n if n else float("nan")
        resolver_precision = resolver_correct / sid_hits if sid_hits else float("nan")
        # implied = sid_recall * resolver_precision = resolver_correct / n(数学等价,免除零)
        implied = resolver_correct / n if n else float("nan")
        return {
            "sid_recall_at_k": sid_recall,
            "resolver_precision": resolver_precision,
            "implied_item_recall": float(implied),
            "n_queries": n,
            "n_sid_hit": sid_hits,
            "k": k,
        }
