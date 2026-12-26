# -*- coding: utf-8 -*-
"""
批次追蹤模擬：一次積分 N 組（不同軌跡、不同控制器模型），公式與 dynamics/simulate.py 相同，
只是把 Newton–Euler 寫成陣列運算，並可在「被控手臂」加上庫倫摩擦。
test_uncertainty.py 逐項比對兩者的結果。只支援對角的慣性張量（沒有負載）。
"""
import numpy as np

from puma560_teaching_gui.dynamics.model import GRAVITY


def _cross(a, b):
    return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class BatchModel:
    """N 組參數。m：(6, N)，Pc、Id（對角慣性）：(6, 3, N)，motor：(6, N)。"""

    def __init__(self, robot, m, Pc, Id, motor):
        self.m, self.Pc, self.Id, self.motor = m, Pc, Id, motor
        self.geo = [(np.cos(r.alpha), np.sin(r.alpha),
                     np.array([r.a, -np.sin(r.alpha) * r.d, np.cos(r.alpha) * r.d])[:, None, None])
                    for r in robot.params.rows]

    @classmethod
    def from_models(cls, models):
        return cls(models[0].robot, np.array([x.m for x in models]).T,
                   np.moveaxis(np.array([x.Pc for x in models]), 0, -1),
                   np.moveaxis(np.array([[np.diag(I) for I in x.Ic] for x in models]), 0, -1),
                   np.array([x.motor_inertia for x in models]).T)

    def rne(self, q, qd, qdd, g):
        """qd、qdd：(6, N, K)；g：純量或 (K,)。回傳 (6, N, K)。公式與 dynamics/rne.py 相同。"""
        c, s = np.cos(q)[:, :, None], np.sin(q)[:, :, None]

        def down(i, v):      # ^{i+1}_i R · v
            ca, sa, _ = self.geo[i]
            y, z = ca * v[1] + sa * v[2], ca * v[2] - sa * v[1]
            return np.stack([c[i] * v[0] + s[i] * y, c[i] * y - s[i] * v[0], z])

        def up(i, v):        # ^i_{i+1} R · v
            ca, sa, _ = self.geo[i]
            x, y = c[i] * v[0] - s[i] * v[1], s[i] * v[0] + c[i] * v[1]
            return np.stack([x, ca * y - sa * v[2], sa * y + ca * v[2]])
        shape = (3,) + qdd.shape[1:]
        w, wd, vd = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        vd[2] = g
        F, N = [], []
        for i in range(6):
            P = self.geo[i][2]
            Pc, Id = self.Pc[i][:, :, None], self.Id[i][:, :, None]
            vd = down(i, _cross(wd, P) + _cross(w, _cross(w, P)) + vd)
            w, wd = down(i, w), down(i, wd)
            wd = np.stack([wd[0] + w[1] * qd[i], wd[1] - w[0] * qd[i], wd[2] + qdd[i]])
            w[2] += qd[i]
            F.append(self.m[i][:, None] * (_cross(wd, Pc) + _cross(w, _cross(w, Pc)) + vd))
            N.append(Id * wd + _cross(w, Id * w))
        tau = np.empty(qdd.shape)
        f, n = F[5], N[5] + _cross(self.Pc[5][:, :, None], F[5])
        tau[5] = n[2]
        for i in range(4, -1, -1):
            fn = up(i + 1, f)
            n = N[i] + up(i + 1, n) + _cross(self.Pc[i][:, :, None], F[i]) + _cross(self.geo[i + 1][2], fn)
            f = fn + F[i]
            tau[i] = n[2]
        return tau

    def inverse(self, q, qd, qdd):
        return self.rne(q, qd[:, :, None], qdd[:, :, None], GRAVITY)[:, :, 0] + self.motor * qdd

    def G(self, q):
        z = np.zeros(q.shape + (1,))
        return self.rne(q, z, z, GRAVITY)[:, :, 0]

    def mass_bias(self, q, qd):
        """回傳 M (N, 6, 6) 與 V + G (6, N)。"""
        N = q.shape[1]
        a, v, g = np.zeros((6, N, 7)), np.zeros((6, N, 7)), np.zeros(7)
        a[range(6), :, range(6)] = 1.0
        v[:, :, 6], g[6] = qd, GRAVITY
        out = self.rne(q, v, a, g)
        M = out[:, :, :6].transpose(1, 0, 2).copy()
        M[:, range(6), range(6)] += self.motor.T
        return M, out[:, :, 6]

    def forward(self, q, qd, tau):
        M, h = self.mass_bias(q, qd)
        return np.linalg.solve(M, (tau - h).T[:, :, None])[:, :, 0].T

    def wrist(self, q):
        """腕心（{6} 原點）在 {0} 的位置 (3, N)，單位 m。"""
        p = np.zeros((3, q.shape[1]))
        for i in range(5, -1, -1):
            ca, sa, P = self.geo[i]
            c, s = np.cos(q[i]), np.sin(q[i])
            x, y = c * p[0] - s * p[1], s * p[0] + c * p[1]
            p = np.stack([x, ca * y - sa * p[2], sa * y + ca * p[2]]) + P[:, :, 0]
        return p


def rk4(model, q, v, tau, h):
    a1 = model.forward(q, v, tau)
    v2 = v + h / 2 * a1
    a2 = model.forward(q + h / 2 * v, v2, tau)
    v3 = v + h / 2 * a2
    a3 = model.forward(q + h / 2 * v2, v3, tau)
    v4 = v + h * a3
    a4 = model.forward(q + h * v3, v4, tau)
    return q + h / 6 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def friction_torque(W, v_free, fc, h, lam, sweeps=60, tol=1e-10):
    """一個步長內的庫倫摩擦力矩 λ（6, N）：|λ_i| ≤ fc_i。

    步末速度 v⁺ = v_free + h·W·λ（W = M⁻¹）。能讓 v⁺_i = 0 就是「黏住」，否則 λ_i = −fc_i·sign(v⁺_i)。
    以 projected Gauss–Seidel 求解，起始值用上一步的 λ。
    """
    v = v_free + h * np.einsum('nij,jn->in', W, lam)
    for _ in range(sweeps):
        change = 0.0
        for i in range(6):
            new = np.clip(lam[i] - v[i] / (h * W[:, i, i]), -fc[i], fc[i])
            d = new - lam[i]
            v = v + h * W[:, :, i].T * d
            lam[i] = new
            change = max(change, np.abs(d).max())
        if change < tol:
            break
    return lam


def simulate(real, hat, kind, Kp, Kv, q0, qf, T, hold, period, steady_window, fc=None, substeps=1):
    """回傳各組指標的 dict。q0、qf：(6, N)；Kp、Kv：(6,)；fc：None 或 (6,) 的庫倫摩擦（N·m）。"""
    n, h = int(round((T + hold) / period)), period / substeps
    Kp, Kv, dq = Kp[:, None], Kv[:, None], qf - q0
    q, v, N = q0.copy(), np.zeros_like(q0), q0.shape[1]
    lam = np.zeros_like(q0)
    move, rest = [np.zeros(N), np.zeros(N), np.zeros((6, N)), 0], [np.zeros(N), np.zeros((6, N)), 0]
    peak = np.zeros((6, N))
    end = n * period
    for k in range(n + 1):
        t = k * period
        s = min(max(t / T, 0.0), 1.0)
        qd = q0 + dq * s**3 * (10 + s * (-15 + 6 * s))
        vd = dq * 30 * s**2 * (1 - s)**2 / T
        ad = dq * 60 * s * (1 - s) * (1 - 2 * s) / T**2
        tau = Kp * (qd - q) + Kv * (vd - v)
        if kind == 'P1':
            tau = tau + hat.G(qd)
        elif kind == 'P2':
            tau = tau + hat.inverse(qd, vd, ad)
        peak = np.maximum(peak, np.abs(tau))
        moving, resting = t <= T + 1e-9, t >= end - steady_window - 1e-9
        if moving or resting:
            e = 1000 * np.linalg.norm(real.wrist(qd) - real.wrist(q), axis=0)
            j = np.degrees(qd - q)
            if moving:
                move = [move[0] + e**2, np.maximum(move[1], e), move[2] + j**2, move[3] + 1]
            if resting:
                rest = [rest[0] + e, rest[1] + np.abs(j), rest[2] + 1]
        if k < n:
            for _ in range(substeps):
                if fc is None:
                    q, v = rk4(real, q, v, tau, h)
                else:
                    v_free = rk4(real, q, v, tau, h)[1]
                    W = np.linalg.inv(real.mass_bias(q, v)[0])
                    lam = friction_torque(W, v_free, fc, h, lam)
                    # h·W·λ 只是線性近似：用實際積分出的步末速度修正一次，黏住的關節才不會緩慢滑動
                    v_end = rk4(real, q, v, tau + lam, h)[1]
                    lam = friction_torque(W, v_end - h * np.einsum('nij,jn->in', W, lam), fc, h, lam)
                    q, v = rk4(real, q, v, tau + lam, h)
    return {'tip_rms': np.sqrt(move[0] / move[3]), 'tip_max': move[1], 'tip_steady': rest[0] / rest[2],
            'joint_rms': np.sqrt((move[2] / move[3]).mean(axis=0)),
            'joint_steady': np.sqrt(((rest[1] / rest[2])**2).mean(axis=0)),
            'end_speed': np.degrees(np.abs(v).max(axis=0)), 'tau_max': peak, 'q_end': q, 'friction': lam}
