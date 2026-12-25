# -*- coding: utf-8 -*-
"""
PUMA560 的速度 Jacobian、奇異點與靜力（Craig Ch.5，修正式 DH）

每個旋轉關節 i 對應 Jacobian 的第 i 個 column，以 {0} 表示：

    ⁰J_i = [ ⁰Ẑ_i × (⁰P_6 − ⁰P_i) ]   上三個 row：{6} 原點的線速度
           [ ⁰Ẑ_i                  ]   下三個 row：{6} 的角速度

修正式 DH 的關節軸 i 就是 {i} 的 Z 軸，所以 Ẑ_i、P_i 直接取自 ⁰_iT。
（標準 DH 用的是 {i−1} 的 Z 軸，不可混用。）

單位：m、rad、N、N·m。
"""
import math
from functools import lru_cache
from typing import NamedTuple, Optional, Sequence

import numpy as np

from puma560_teaching_gui.puma560_kinematics import Puma560


@lru_cache(maxsize=1)
def _default_robot() -> Puma560:
    """預設手臂；DH 參數只從 dh_params.yaml 讀取一次。"""
    return Puma560()


def jacobian(q: Sequence[float], robot: Optional[Puma560] = None) -> np.ndarray:
    """回傳 6×6 的 ⁰J，使 [⁰v_6; ⁰ω_6] = ⁰J · θ̇。

    robot 省略時使用 dh_params.yaml 的預設手臂。
    """
    robot = robot or _default_robot()
    T = np.eye(4)
    Z, P = [], []
    for T_link in robot.link_transforms(q):
        T = T @ T_link               # ⁰_iT
        Z.append(T[:3, 2])           # ⁰Ẑ_i
        P.append(T[:3, 3])           # ⁰P_i
    J = np.empty((6, 6))
    for i in range(6):
        J[:3, i] = np.cross(Z[i], P[5] - P[i])
        J[3:, i] = Z[i]
    return J


def static_torque(q: Sequence[float], F: Sequence[float],
                  robot: Optional[Puma560] = None) -> np.ndarray:
    """靜力關係 τ = ⁰Jᵀ · ⁰F，回傳 6 個關節力矩（N·m）。

    F = [fx, fy, fz, nx, ny, nz]：以 {0} 表示、作用於 {6} 原點。
    依 Craig 的慣例，F 是手臂「施加給環境」的力與力矩，
    τ 是維持靜力平衡所需的關節力矩（不含手臂自重）。
    若已知的是環境施加給手臂的力，要先把 F 變號。
    """
    F = np.asarray(F, dtype=float)
    if F.shape != (6,):
        raise ValueError('F 需要 6 個分量 [fx, fy, fz, nx, ny, nz]')
    return jacobian(q, robot).T @ F


class SingularityFactors(NamedTuple):
    """det(⁰J) 的三個因子，任一個為 0 就是奇異。"""
    wrist: float      # sinθ5：為 0 時 Ẑ4 與 Ẑ6 共線
    elbow: float      # a3·s3 + d4·c3（m）：為 0 時手臂伸直或完全折回
    shoulder: float   # a2·c2 + a3·c23 − d4·s23（m）：為 0 時腕心落在含 Ẑ1、Ẑ2 的平面上


def singularity_factors(q: Sequence[float],
                        robot: Optional[Puma560] = None) -> SingularityFactors:
    """把 det(⁰J) 拆成手腕、手肘、肩部三個因子，用來分辨是哪一種奇異。

        det(⁰J) = −a2 · wrist · elbow · shoulder
    """
    robot = robot or _default_robot()
    s3, c3 = math.sin(q[2]), math.cos(q[2])
    th23 = q[1] + q[2]
    return SingularityFactors(
        wrist=math.sin(q[4]),
        elbow=robot.a3 * s3 + robot.d4 * c3,
        shoulder=(robot.a2 * math.cos(q[1]) + robot.a3 * math.cos(th23)
                  - robot.d4 * math.sin(th23)))


NEAR_SINGULAR = 0.05     # 本專案自訂：正規化因子小於此值視為「接近奇異」（手腕約 2.9°）
SINGULAR = 1e-6          # 小於此值視為奇異

SINGULARITY_TEXT = {
    'wrist': ('手腕奇異', 'Ẑ4 與 Ẑ6 共線，θ4 和 θ6 轉同一個方向；'
                        '失去繞「同時垂直 Ẑ4 與 Ẑ5」那個方向的轉動。'),
    'elbow': ('手肘奇異', '手臂伸直或完全折回；關節 2、3 無法再讓腕心沿「關節 2 軸到腕心」的連線伸縮。'),
    'shoulder': ('肩部奇異', '腕心落在含 Ẑ1、平行 Ẑ2 的平面上；腕心失去沿 Ẑ2 方向的移動。'),
}


def near_singularities(q: Sequence[float], robot: Optional[Puma560] = None):
    """回傳接近奇異的種類：[(名稱, 正規化因子的絕對值), ...]，沒有則為空串列。

    手肘、肩部因子的單位是 m，先除以各自可能的最大值，才能用同一個門檻判斷。
    """
    robot = robot or _default_robot()
    f = singularity_factors(q, robot)
    forearm = math.hypot(robot.a3, robot.d4)
    size = {'wrist': 1.0, 'elbow': forearm, 'shoulder': robot.a2 + forearm}
    found = [(k, abs(getattr(f, k)) / size[k]) for k in size]
    return [(k, v) for k, v in found if v < NEAR_SINGULAR]
