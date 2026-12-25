# -*- coding: utf-8 -*-
"""
通用的遞迴 Newton–Euler 逆動力學（Craig Ch.6，修正式 DH，旋轉關節）

與特定手臂無關：連桿轉換、質量、質心、慣性都由呼叫端給定，2 軸或 6 軸共用。
變數名稱對應 Craig：w=ω、wd=ω̇、vd=v̇、Pc=ⁱP_Ci、Ic=^{Ci}I_i。
"""
from typing import Sequence

import numpy as np


def cross(a, b):
    """三維外積（np.cross 處理單一向量時很慢，所以直接展開三個分量）。"""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def rne(T_links: Sequence[np.ndarray], qd: Sequence[float], qdd: Sequence[float],
        m: Sequence[float], Pc: Sequence[np.ndarray], Ic: Sequence[np.ndarray],
        vd0: Sequence[float]) -> np.ndarray:
    """逆動力學：由運動求各關節力矩 τ（N·m）。

    T_links：[⁰₁T, ¹₂T, …, ⁿ⁻¹ₙT]，已代入關節角
    qd, qdd：關節速度、加速度（rad/s、rad/s²）
    m      ：各連桿質量（kg）
    Pc     ：各連桿質心位置 ⁱP_Ci，以 {i} 表示（m）
    Ic     ：各連桿對「質心」的慣性張量，座標軸與 {i} 平行（kg·m²）
    vd0    ：基座加速度 ⁰v̇₀ = 重力加速度的反方向。
             {0} 的 Z 軸朝上時為 [0, 0, +9.81]；不計重力時為 [0, 0, 0]

    同一姿態可一次算 K 組：qd、qdd 給 (n, K)、vd0 給 (3, K)，回傳 (n, K)，
    每個 column 是一組獨立的輸入。求 M 時用它省下重複的往外、往回傳。
    """
    n = len(T_links)
    qd = np.asarray(qd, dtype=float)
    qdd = np.asarray(qdd, dtype=float)
    vd = np.asarray(vd0, dtype=float)
    w = np.zeros(vd.shape)
    wd = np.zeros(vd.shape)
    F, N = [], []

    # ---- 往外傳：速度、加速度 → 每根連桿的 F、N ----
    for i in range(n):
        R = T_links[i][:3, :3].T          # ^{i+1}_i R
        P = T_links[i][:3, 3]             # ^i P_{i+1}
        # v̇ 要先算，因為它用的是「上一根」連桿的 ω、ω̇
        vd = R @ (cross(wd, P) + cross(w, cross(w, P)) + vd)
        w_in = R @ w
        # w_in × θ̇Ẑ = [wy·θ̇, −wx·θ̇, 0]
        wd = R @ wd + np.array([w_in[1] * qd[i], -w_in[0] * qd[i], qdd[i]])
        w = w_in
        w[2] += qd[i]                     # + θ̇Ẑ
        vdc = cross(wd, Pc[i]) + cross(w, cross(w, Pc[i])) + vd
        F.append(m[i] * vdc)
        N.append(Ic[i] @ wd + cross(w, Ic[i] @ w))

    # ---- 往回傳：力、力矩 → 關節力矩 ----
    tau = np.zeros(qd.shape)
    f = nn = None                         # 末端沒有外力
    for i in range(n - 1, -1, -1):
        if i < n - 1:
            R = T_links[i + 1][:3, :3]    # ^i_{i+1} R
            f_next = R @ f
            nn = N[i] + R @ nn + cross(Pc[i], F[i]) + cross(T_links[i + 1][:3, 3], f_next)
            f = f_next + F[i]
        else:
            nn = N[i] + cross(Pc[i], F[i])
            f = F[i]
        tau[i] = nn[2]                    # τ = nᵀ Ẑ
    return tau
