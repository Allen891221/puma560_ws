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


class TrackingResult:
    """追蹤模擬的時間歷程與指標。角度誤差以度、末端位置誤差以 mm 表示。"""

    def __init__(self, robot, traj, t, q, qd, tau, steady_window):
        self.t, self.q, self.qd, self.tau, self.T = t, q, qd, tau, traj.T
        self.q_des = np.array([traj(tk)[0] for tk in t])
        self.err_deg = np.degrees(self.q_des - q)
        self.tip_err_mm = 1000 * np.array(
            [np.linalg.norm(robot.fk(a)[:3, 3] - robot.fk(b)[:3, 3])
             for a, b in zip(self.q_des, q)])
        move = t <= traj.T + 1e-9                      # 運動中
        rest = t >= t[-1] - steady_window - 1e-9       # 停留的最後一段
        self.metrics = {
            'tip_rms': _rms(self.tip_err_mm[move]), 'tip_max': float(self.tip_err_mm[move].max()),
            'tip_steady': float(self.tip_err_mm[rest].mean()),
            'joint_rms': _rms(self.err_deg[move]), 'joint_max': np.abs(self.err_deg[move]).max(axis=0),
            'joint_steady': np.abs(self.err_deg[rest]).mean(axis=0),
            'tau_max': np.abs(tau).max(axis=0)}


def _rms(x):
    r = np.sqrt(np.mean(np.square(x), axis=0))
    return float(r) if np.ndim(r) == 0 else r


def simulate_tracking(true_model, controller, traj, period, substeps, hold, steady_window):
    """真實手臂 true_model 由 controller 控制去追 traj，結束後再停留 hold 秒。

    每個控制週期開始時算一次力矩，週期內保持不變；週期內以 substeps 步 RK4 積分。
    初始狀態等於軌跡起點、速度為 0。
    """
    n = int(round((traj.T + hold) / period))
    t = np.arange(n + 1) * period
    q, qd = traj(0.0)[0].copy(), np.zeros(6)
    Q, Qd, Tau = np.empty((n + 1, 6)), np.empty((n + 1, 6)), np.empty((n + 1, 6))
    for k in range(n + 1):
        tau = controller(q, qd, traj(t[k]))
        Q[k], Qd[k], Tau[k] = q, qd, tau
        if k < n:
            for _ in range(substeps):
                q, qd = rk4_step(true_model, q, qd, tau, period / substeps)
    return TrackingResult(true_model.robot, traj, t, Q, Qd, Tau, steady_window)
