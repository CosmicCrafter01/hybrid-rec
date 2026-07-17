"""可复现性开关 —— A/B 对照的地基。

为什么必须有这个
----------------
A/B 对照(sid_a vs sid_b)若不稳,两路数字的差异里就混进了随机波动,任何"A 优于 B"
都不可信。这是做对照实验的前提,不是锦上添花。

非确定性有**两个**来源,缺一不可(见 tests/test_sid.py::test_rqvae_is_deterministic):

1. **模型参数初始化未 seed**。曾经 RQVAE 只在 fit() 里 seed,而 encoder MLP / codebooks
   的随机权重是在 __init__ 里初始化的 —— 两次构造拿到不同初始权重,最终码本不同。
   已在各 nn.Module 的 __init__ 里 seed(RQVAE / 双塔 / GRU 都是);

2. **CPU intra-op 多线程的浮点归约顺序**。多线程下浮点加法结合律不成立,同 seed 同输入
   也会跑出不同结果。这**不是** CUDA 原子加(那是显卡的事)—— 是 CPU 多线程归约。
   实测:单线程下 RQVAE 两次出同一码本,多线程下不一定。

对本项目,**可复现性 > 速度**。RQVAE / 双塔 / GRU 都是小模型,单线程 CPU 慢一点无妨
(万级 item、几万样本,单线程也就几分钟到十几分钟)。换来的是每个数字都能复现、
每个对照都稳 —— 这个交易稳赚。
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_determinism(seed: int = 42, single_thread: bool = True) -> None:
    """在实验入口调用一次,固定整条管线的随机性。

    参数
    ----------
    seed : 全局种子
    single_thread : 是否强制 torch 单线程。默认 True —— 这是消除 CPU 多线程浮点归约
        非确定性的手段。设 False 会更快,但同 seed 不再保证同结果,**不要**在需要
        报数或做对照的实验里关掉它。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if single_thread:
        # intra-op 单线程是消除浮点归约非确定的关键(实测充分)。
        torch.set_num_threads(1)
        # interop 线程数只能在任何并行工作启动前设一次,重复设或已启动会抛 RuntimeError。
        # 它只是次要保险(op 之间的并行),设不上也无妨 —— 尽力而为,不因此崩。
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
