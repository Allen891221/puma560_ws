# -*- coding: utf-8 -*-
"""以固定步長 RK4 積分手臂的運動方程式。"""
import numpy as np

from puma560_teaching_gui.dynamics.controllers import Controller, pd_gains
from puma560_teaching_gui.dynamics.model import PumaDynamics
from puma560_teaching_gui.dynamics.trajectory import QuinticTrajectory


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
    """追蹤模擬的時間歷程與指標。角度誤差以度、位置誤差以 mm 表示。

    tip_* 指標都是腕心（{6} 原點）的位置誤差，不受關節 4～6 影響；
    固定在 {6} 上其他點（例如負載）的誤差用 point_metrics() 計算。"""

    def __init__(self, robot, traj, t, q, qd, tau, steady_window):
        self.t, self.q, self.qd, self.tau, self.T = t, q, qd, tau, traj.T
        self.q_des = np.array([traj(tk)[0] for tk in t])
        self.err_deg = np.degrees(self.q_des - q)
        self.robot = robot
        self.tip_err_mm = self.point_error_mm((0.0, 0.0, 0.0))
        self._move = move = t <= traj.T + 1e-9                      # 運動中
        self._rest = rest = t >= t[-1] - steady_window - 1e-9       # 停留的最後一段
        self.metrics = {
            'tip_rms': _rms(self.tip_err_mm[move]), 'tip_max': float(self.tip_err_mm[move].max()),
            'tip_steady': float(self.tip_err_mm[rest].mean()),
            'joint_rms': _rms(self.err_deg[move]), 'joint_max': np.abs(self.err_deg[move]).max(axis=0),
            'joint_steady': np.abs(self.err_deg[rest]).mean(axis=0),
            'tau_max': np.abs(tau).max(axis=0)}

    def point_error_mm(self, p):
        """固定在 {6} 上的點 p（以 {6} 表示，m）的位置誤差歷程（mm）。"""
        p = np.r_[np.asarray(p, dtype=float), 1.0]
        return 1000 * np.array([np.linalg.norm(((self.robot.fk(a) - self.robot.fk(b)) @ p)[:3])
                                for a, b in zip(self.q_des, self.q)])

    def point_metrics(self, p):
        """點 p 的 (運動 RMS, 運動最大, 穩態) 位置誤差（mm）。"""
        e = self.point_error_mm(p)
        return _rms(e[self._move]), float(e[self._move].max()), float(e[self._rest].mean())


def _rms(x):
    r = np.sqrt(np.mean(np.square(x), axis=0))
    return float(r) if np.ndim(r) == 0 else r


def simulate_tracking(true_model, controller, traj, period, substeps, hold, steady_window,
                      progress=None):
    """真實手臂 true_model 由 controller 控制去追 traj，結束後再停留 hold 秒。

    每個控制週期開始時算一次力矩，週期內保持不變；週期內以 substeps 步 RK4 積分。
    初始狀態等於軌跡起點、速度為 0。
    progress(比例 0～1) 每 50 個週期呼叫一次；它回傳 False 時中止模擬並回傳 None。
    """
    n = int(round((traj.T + hold) / period))
    t = np.arange(n + 1) * period
    q, qd = traj(0.0)[0].copy(), np.zeros(6)
    Q, Qd, Tau = np.empty((n + 1, 6)), np.empty((n + 1, 6)), np.empty((n + 1, 6))
    for k in range(n + 1):
        if progress is not None and k % 50 == 0 and progress(k / n) is False:
            return None
        tau = controller(q, qd, traj(t[k]))
        Q[k], Qd[k], Tau[k] = q, qd, tau
        if k < n:
            for _ in range(substeps):
                q, qd = rk4_step(true_model, q, qd, tau, period / substeps)
    return TrackingResult(true_model.robot, traj, t, Q, Qd, Tau, steady_window)


def run_case(cfg, kind, q0, qf, T, scale=1.0, payload=0.0, period_factor=1, substeps=None,
             progress=None):
    """依 simulation_params.yaml 的設定 cfg 跑一組模擬；實驗腳本與 GUI 共用。

    scale：控制器模型的質量與連桿慣性倍率；payload：真實手臂 {6} 上的負載（kg），控制器不知道。
    回傳 (TrackingResult 或 None, 真實手臂的模型)。
    """
    ct = cfg['control']
    nominal = PumaDynamics(include_motor_inertia=True)
    real = nominal.with_payload(payload, cfg['experiments']['payload_position'])
    traj = QuinticTrajectory(q0, qf, T)
    ctrl = Controller(kind, nominal.scaled(scale), *pd_gains(nominal, traj.q0, ct['Kp'], ct['Kv']),
                      ct['Kp'], ct['Kv'])
    result = simulate_tracking(real, ctrl, traj, ct['period'] * period_factor,
                               substeps or ct['substeps'], ct['hold'], ct['steady_window'], progress)
    return result, real


def torque_breakdown(model, result, step=10):
    """沿模擬的實際軌跡，把控制器施加的力矩拆成慣性、速度、重力三項（每 step 筆取一筆）。

    沒有摩擦時 τ = M·Θ̈ + V + G，所以慣性項 = τ − V − G。
    """
    k = np.arange(0, len(result.t), step)
    V = np.array([model.V(q, qd) for q, qd in zip(result.q[k], result.qd[k])])
    G = np.array([model.G(q) for q in result.q[k]])
    tau = result.tau[k]
    return {'t': result.t[k], 'inertia': tau - V - G, 'velocity': V, 'gravity': G, 'total': tau}
