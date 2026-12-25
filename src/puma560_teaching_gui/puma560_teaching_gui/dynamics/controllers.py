# -*- coding: utf-8 -*-
"""
四種控制器。E = Θ_d − Θ；model 是「控制器內的模型」，可能與真實手臂不同（公式中的 ^）。

    P0  PD            τ = Kp·E + Kv·Ė
    P1  PD＋重力前饋   P0 + Ĝ(Θ_d)
    P2  PD＋完整前饋   P0 + M̂(Θ_d)Θ̈_d + V̂(Θ_d, Θ̇_d) + Ĝ(Θ_d)
    P3  計算力矩控制   M̂(Θ)(Θ̈_d + kv·Ė + kp·E) + V̂(Θ, Θ̇) + Ĝ(Θ)

P0、P1、P2 使用完全相同的 Kp、Kv，差別只在前饋補了多少力矩；這個「相同 PD 增益、
逐層增加前饋」的比較方式參考 Pham 與 Phung, Automation 2026, 7(6), 223。
增益數值為本專案自訂。P3 的回授會乘上 M̂(Θ)，等效增益不固定，只作補充比較。
"""
import numpy as np

KINDS = ('P0', 'P1', 'P2', 'P3')
NAMES = {'P0': 'P0 PD', 'P1': 'P1 PD＋重力前饋', 'P2': 'P2 PD＋完整前饋', 'P3': 'P3 計算力矩控制'}


def pd_gains(true_model, q_start, kp, kv):
    """P0～P2 的每軸增益：kp·M_ii、kv·M_ii，M_ii 取自真實模型（不含負載）在軌跡起點的值。"""
    Mii = np.diag(true_model.M(q_start))
    return kp * Mii, kv * Mii


class Controller:
    def __init__(self, kind, model, Kp, Kv, kp, kv):
        """Kp、Kv：P0～P2 的每軸增益；kp、kv：P3 用的純量增益。"""
        if kind not in KINDS:
            raise ValueError('未知的控制器：%s' % kind)
        self.kind, self.model = kind, model
        self.Kp, self.Kv, self.kp, self.kv = Kp, Kv, kp, kv

    def __call__(self, q, qd, desired):
        """desired = (Θ_d, Θ̇_d, Θ̈_d)，回傳關節力矩（N·m）。"""
        q_d, qd_d, qdd_d = desired
        E, Ed = q_d - q, qd_d - qd
        if self.kind == 'P3':
            return self.model.inverse(q, qd, qdd_d + self.kv * Ed + self.kp * E)
        tau = self.Kp * E + self.Kv * Ed
        if self.kind == 'P1':
            tau = tau + self.model.G(q_d)
        elif self.kind == 'P2':
            tau = tau + self.model.inverse(q_d, qd_d, qdd_d)
        return tau
