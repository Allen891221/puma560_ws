# -*- coding: utf-8 -*-
"""以固定步長 RK4 積分手臂的運動方程式。"""
import numpy as np


def rk4_step(model, q, qd, tau, h):
    """前進一步 h（s）；步長內關節力矩 tau 固定。回傳新的 (q, qd)。"""
    k1v = model.forward(q, qd, tau)
    q2, v2 = q + h / 2 * qd, qd + h / 2 * k1v
    k2v = model.forward(q2, v2, tau)
    q3, v3 = q + h / 2 * v2, qd + h / 2 * k2v
    k3v = model.forward(q3, v3, tau)
    q4, v4 = q + h * v3, qd + h * k3v
    k4v = model.forward(q4, v4, tau)
    return (q + h / 6 * (qd + 2 * v2 + 2 * v3 + v4),
            qd + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


def free_swing(model, q0, qd0, duration, h):
    """τ = 0 自由擺動，回傳每一步的 (動能, 位能)（J）。"""
    q, qd = np.array(q0, dtype=float), np.array(qd0, dtype=float)
    K, U = [], []
    n = int(round(duration / h))
    for k in range(n + 1):
        K.append(model.kinetic_energy(q, qd))
        U.append(model.potential_energy(q))
        if k < n:
            q, qd = rk4_step(model, q, qd, np.zeros(6), h)
    return np.array(K), np.array(U)
