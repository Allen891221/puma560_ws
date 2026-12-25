# -*- coding: utf-8 -*-
"""
關節空間的五次多項式軌跡（Craig Ch.7）

起點與終點的速度、加速度都是 0。令 s = t/T：

    θ(t) = θ0 + (θf − θ0)·(10s³ − 15s⁴ + 6s⁵)

所有關節同時開始、同時結束。最大速度在中點，為 1.875·|θf − θ0|/T。
"""
import numpy as np


class QuinticTrajectory:
    def __init__(self, q0, qf, duration):
        if duration <= 0:
            raise ValueError('軌跡時間必須大於 0')
        self.q0 = np.array(q0, dtype=float)
        self.dq = np.array(qf, dtype=float) - self.q0
        self.T = float(duration)

    def __call__(self, t):
        """回傳 (q, qd, qdd)；t 超出 [0, T] 時停在端點。"""
        s = min(max(t / self.T, 0.0), 1.0)
        return (self.q0 + self.dq * s**3 * (10 + s * (-15 + 6 * s)),
                self.dq * 30 * s**2 * (1 - s)**2 / self.T,
                self.dq * 60 * s * (1 - s) * (1 - 2 * s) / self.T**2)

    def peak_velocity(self):
        """各關節的最大速度（rad/s）。"""
        return 1.875 * np.abs(self.dq) / self.T
