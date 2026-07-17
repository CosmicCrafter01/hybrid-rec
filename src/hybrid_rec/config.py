"""SID 配置注册表 —— 按名加载 configs/*.yaml。

为什么配置必须落文件
--------------------
"SIDA 的离线诊断能筛出好配置"这一主张,只有在下游对同样的 A/B 配置跑出对照时才可被证伪。
配置若散在代码或命令行里,对照实验无处安放,复现也无从谈起 —— 半年后没人知道当时
那个 0.04 是哪套超参跑的。

为什么它在顶层而不在 sid/
-------------------------
本模块要产出 `GenerativeConfig`,即依赖 retrieval 层;而 retrieval 层依赖 sid 层
(generative 要用 resolver 与 trie)。若把它放进 sid/,依赖就成了环。

分层是单向的:config → {retrieval, sid},retrieval → sid,sid 不依赖任何上层。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List

import yaml

from hybrid_rec.retrieval.generative import GenerativeConfig

# 仓库根下的 configs/。config.py 位于 src/hybrid_rec/ → 上溯两层。
_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "configs"))


@dataclass
class SIDConfig:
    """一套完整的 SID 实验配置。

    sida_verdict / verdict_basis 只表达**离线诊断的预判**。系统不得据此调整任何
    下游行为 —— 若预判能影响评测,那这场对照实验就自我实现了。
    """

    name: str
    sida_verdict: str
    verdict_basis: str
    rqvae: Dict[str, Any]
    generator: Dict[str, Any]

    def generative_config(self, device: str = "cpu") -> GenerativeConfig:
        """据本配置构造生成器配置。codebook_size / n_levels 必须与 RQ-VAE 一致 ——
        不一致会让生成器的 vocab 与实际 SID 空间错位,这里直接对齐而非让调用方手抄。
        """
        return GenerativeConfig(
            codebook_size=int(self.rqvae["codebook_size"]),
            n_levels=int(self.rqvae["n_levels"]),
            device=device,
            **{k: v for k, v in self.generator.items()},
        )


def available_configs(config_dir: str = _CONFIG_DIR) -> List[str]:
    """列出可用配置名。"""
    if not os.path.isdir(config_dir):
        return []
    return sorted(
        os.path.splitext(f)[0] for f in os.listdir(config_dir) if f.endswith((".yaml", ".yml"))
    )


def load_sid_config(name: str, config_dir: str = _CONFIG_DIR) -> SIDConfig:
    """按名加载配置。

    未知配置名直接报错并列出可用名 —— **不静默回退到默认值**。
    静默回退是最坏的失败:实验照跑、数字照出,但跑的根本不是你以为的那套配置。
    """
    path = None
    for ext in (".yaml", ".yml"):
        candidate = os.path.join(config_dir, name + ext)
        if os.path.exists(candidate):
            path = candidate
            break
    if path is None:
        avail = available_configs(config_dir)
        raise FileNotFoundError(
            f"未知配置名 {name!r}(在 {config_dir} 下)。"
            f"可用配置:{', '.join(avail) if avail else '(无)'}"
        )

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    missing = [f for f in ("name", "sida_verdict", "verdict_basis", "rqvae", "generator") if f not in raw]
    if missing:
        raise ValueError(f"配置 {name!r} 缺少必需字段:{', '.join(missing)}")
    if raw["sida_verdict"] not in ("good", "bad"):
        raise ValueError(
            f"配置 {name!r} 的 sida_verdict={raw['sida_verdict']!r} 非法,必须是 'good' 或 'bad'"
        )

    return SIDConfig(
        name=str(raw["name"]),
        sida_verdict=str(raw["sida_verdict"]),
        verdict_basis=str(raw["verdict_basis"]).strip(),
        rqvae=dict(raw["rqvae"]),
        generator=dict(raw["generator"]),
    )
