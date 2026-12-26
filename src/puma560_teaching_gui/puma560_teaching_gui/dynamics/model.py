# -*- coding: utf-8 -*-
"""
PUMA560 的 6 軸動力學模型（Craig Ch.6）

    τ = M(Θ)·Θ̈ + V(Θ, Θ̇) + G(Θ)

各項都由同一個 rne() 取得：
    G(Θ)          ：Θ̇ = 0、Θ̈ = 0，開重力
    V(Θ, Θ̇)       ：Θ̈ = 0，關重力
    M 的第 j 個 column：Θ̇ = 0、Θ̈ = 第 j 個單位向量，關重力

質量、質心、慣性只從 dynamics_params.yaml 讀取；連桿轉換取自 Puma560.link_transforms()。
第一版忽略摩擦。
"""
import copy
import os
from typing import Optional, Sequence

import numpy as np
import yaml

from puma560_teaching_gui.dynamics.rne import rne
from puma560_teaching_gui.puma560_kinematics import Puma560, default_dh_path

GRAVITY = 9.81   # m/s²


def config_path(filename: str) -> str:
    """找出 puma560_description/config/ 內設定檔的位置，搜尋順序比照 default_dh_path()。

      1. 環境變數 PUMA560_CONFIG_DIR 指定的目錄
      2. 與 dh_params.yaml 相同的目錄（source 過 ROS 時為已安裝的 share 目錄）
      3. 原始碼目錄（尚未重新 colcon build 時）
    """
    env = os.environ.get('PUMA560_CONFIG_DIR')
    if env:
        return os.path.join(env, filename)
    p = os.path.join(os.path.dirname(default_dh_path()), filename)
    if os.path.isfile(p):
        return p
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(
        here, '..', '..', '..', 'puma560_description', 'config', filename))


def load_config(filename: str) -> dict:
    with open(config_path(filename), encoding='utf-8') as f:
        return yaml.safe_load(f)


class PumaDynamics:
    """PUMA560 動力學。q、qd、qdd 都是 6 個值（rad、rad/s、rad/s²），力矩單位 N·m。"""

    def __init__(self, robot: Optional[Puma560] = None, params_path: Optional[str] = None,
                 include_motor_inertia: bool = True):
        self.robot = robot or Puma560()
        with open(params_path or config_path('dynamics_params.yaml'), encoding='utf-8') as f:
            data = yaml.safe_load(f)
        links = sorted(data['links'], key=lambda d: d['i'])
        # link 1 未提供的值以 0 代入：它只繞鉛直的 Z1 轉，這些值不出現在動力學方程式中
        zero = lambda v: 0.0 if v is None else float(v)   # noqa: E731
        self.m = np.array([zero(d['m']) for d in links])
        self.Pc = [np.array([zero(v) for v in (d['Pc'] or [None] * 3)]) for d in links]
        self.Ic = [np.diag([zero(v) for v in d['I_diag']]) for d in links]
        self.include_motor_inertia = include_motor_inertia
        self.motor_inertia = np.array(data['motors']['effective_inertia'], dtype=float)
        self.max_torque = np.array(data['motors']['max_torque'], dtype=float)

    # ---- 衍生模型 ----------------------------------------------------
    def scaled(self, factor: float, scale_motor: bool = False) -> 'PumaDynamics':
        """質量與連桿慣性同乘 factor（質心不變），用來模擬控制器內不準的模型。

        馬達慣性預設不變：它由另外的方法量測，與連桿的質量、慣性是不同來源的誤差。
        """
        new = copy.deepcopy(self)
        new.m = self.m * factor
        new.Ic = [Ic * factor for Ic in self.Ic]
        if scale_motor:
            new.motor_inertia = self.motor_inertia * factor
        return new

    def perturbed(self, mass: float = 1.0, com: float = 1.0, inertia: float = 1.0,
                  motor: float = 1.0) -> 'PumaDynamics':
        """四類參數各自乘上倍率，其餘保持原值，用來比較哪一類參數的誤差影響最大。

        mass：質量，「對質心」的慣性張量不跟著變；com：質心位置 ⁱP_Ci（以 {i} 原點為基準等比例縮放）；
        inertia：對質心的連桿慣性；motor：馬達等效慣性。
        """
        new = copy.deepcopy(self)
        new.m = self.m * mass
        new.Pc = [P * com for P in self.Pc]
        new.Ic = [Ic * inertia for Ic in self.Ic]
        new.motor_inertia = self.motor_inertia * motor
        return new

    def with_payload(self, mass: float, position: Sequence[float]) -> 'PumaDynamics':
        """在 link 6 上固定一個點質量；position 以 {6} 表示（m）。

        併入 link 6：新質心為加權平均，兩者的慣性用平行軸定理移到新質心。
        """
        new = copy.deepcopy(self)
        if mass == 0.0:
            return new
        p = np.asarray(position, dtype=float)
        m6, c6 = self.m[5], self.Pc[5]
        m = m6 + mass
        c = (m6 * c6 + mass * p) / m

        def shift(mi, r):
            return mi * (r @ r * np.eye(3) - np.outer(r, r))
        new.m[5] = m
        new.Pc[5] = c
        new.Ic[5] = self.Ic[5] + shift(m6, c6 - c) + shift(mass, p - c)
        return new

    # ---- 逆動力學 ----------------------------------------------------
    def _rne(self, T, qd, qdd, g):
        tau = rne(T, qd, qdd, self.m, self.Pc, self.Ic, (0.0, 0.0, g))
        if self.include_motor_inertia:
            tau = tau + self.motor_inertia * qdd
        return tau

    def inverse(self, q, qd, qdd) -> np.ndarray:
        """τ = M·Θ̈ + V + G，一次算完。"""
        return self._rne(self.robot.link_transforms(q), qd, np.asarray(qdd, dtype=float), GRAVITY)

    def G(self, q) -> np.ndarray:
        """重力項：靜止時支撐手臂所需的關節力矩。"""
        z = np.zeros(6)
        return self._rne(self.robot.link_transforms(q), z, z, GRAVITY)

    def V(self, q, qd) -> np.ndarray:
        """速度項：Coriolis 力與離心力。"""
        return self._rne(self.robot.link_transforms(q), qd, np.zeros(6), 0.0)

    def M(self, q) -> np.ndarray:
        """質量矩陣（6×6）。"""
        return self._mass_matrix(self.robot.link_transforms(q))

    def _mass_matrix(self, T):
        M = rne(T, np.zeros((6, 6)), np.eye(6), self.m, self.Pc, self.Ic, np.zeros((3, 6)))
        return M + np.diag(self.motor_inertia) if self.include_motor_inertia else M

    # ---- 正動力學 ----------------------------------------------------
    def forward(self, q, qd, tau) -> np.ndarray:
        """Θ̈ = M⁻¹(τ − V − G)。"""
        # 一次算 7 組：前 6 個 column 是 M，最後一個 column 是 V + G
        qds, vd0 = np.zeros((6, 7)), np.zeros((3, 7))
        qds[:, 6] = qd
        vd0[2, 6] = GRAVITY
        out = rne(self.robot.link_transforms(q), qds, np.eye(6, 7),
                  self.m, self.Pc, self.Ic, vd0)
        M = out[:, :6]
        if self.include_motor_inertia:
            M = M + np.diag(self.motor_inertia)
        return np.linalg.solve(M, np.asarray(tau) - out[:, 6])

    # ---- 能量 --------------------------------------------------------
    def potential_energy(self, q) -> float:
        """U = Σ m·g·z_C，只用 FK 與質心位置，不經過 rne()。"""
        U, T = 0.0, np.eye(4)
        for i, Ti in enumerate(self.robot.link_transforms(q)):
            T = T @ Ti
            U += self.m[i] * GRAVITY * (T[2, :3] @ self.Pc[i] + T[2, 3])
        return U

    def kinetic_energy(self, q, qd) -> float:
        qd = np.asarray(qd, dtype=float)
        return 0.5 * qd @ self.M(q) @ qd
