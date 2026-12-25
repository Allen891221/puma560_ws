# -*- coding: utf-8 -*-
"""階段 2 驗收：通用 Newton–Euler 用平面 2 連桿的標準答案檢查。"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from puma560_teaching_gui.dynamics.rne import cross, rne  # noqa: E402
from puma560_teaching_gui.puma560_kinematics import craig_link_transform  # noqa: E402

M1 = M2 = L1 = L2 = 1.0
LC = 0.5
IZZ = 1.0 / 12.0
G = 9.81
TOL = 1e-9
G_ON, G_OFF = [0.0, G, 0.0], [0.0, 0.0, 0.0]   # 重力沿 −Y0


def tau2(th, qd, qdd, vd0):
    T = [craig_link_transform(0.0, 0.0, th[0], 0.0),
         craig_link_transform(0.0, L1, th[1], 0.0)]
    Pc = [np.array([LC, 0.0, 0.0])] * 2
    # 刻意給非零的 Ixx、Iyy：平面運動不應受它們影響
    return rne(T, qd, qdd, [M1, M2], Pc, [np.diag([0.3, 0.7, IZZ])] * 2, vd0)


def closed_form(th, qd):
    """未四捨五入的 Lagrange 解析解。"""
    c2, s2 = math.cos(th[1]), math.sin(th[1])
    c1, c12 = math.cos(th[0]), math.cos(th[0] + th[1])
    m22 = IZZ + M2 * LC ** 2
    m12 = m22 + M2 * L1 * LC * c2
    m11 = 2 * IZZ + M1 * LC ** 2 + M2 * (L1 ** 2 + LC ** 2 + 2 * L1 * LC * c2)
    h = M2 * L1 * LC * s2
    V = [-h * (2 * qd[0] * qd[1] + qd[1] ** 2), h * qd[0] ** 2]
    g2 = M2 * G * LC * c12
    return np.array([[m11, m12], [m12, m22]]), np.array(V), \
        np.array([(M1 * LC + M2 * L1) * G * c1 + g2, g2])


def mvg(th, qd):
    M = np.column_stack([tau2(th, [0, 0], e, G_OFF) for e in np.eye(2)])
    return M, tau2(th, qd, [0, 0], G_OFF), tau2(th, [0, 0], [0, 0], G_ON)


# 計畫表格中的數值（四捨五入到 4 位），防止解析解本身寫錯
TABLE = {
    0: ([[2.6667, 0.8333], [0.8333, 0.3333]], [0, 0], [19.62, 4.905]),
    90: ([[1.6667, 0.3333], [0.3333, 0.3333]], [-1.5, 0.5], [14.715, 0]),
}


@pytest.mark.parametrize('deg', [0, 90])
def test_standard_answer(deg):
    th = np.radians([0, deg])
    for got, exact, table in zip(mvg(th, [1, 1]), closed_form(th, [1, 1]), TABLE[deg]):
        np.testing.assert_allclose(got, exact, rtol=0, atol=TOL)
        np.testing.assert_allclose(got, table, rtol=0, atol=5.1e-5)


def test_random_states_match_closed_form():
    rng = np.random.default_rng(601)
    for _ in range(100):
        th, qd, qdd = rng.uniform(-3, 3, (3, 2))
        M, V, Gv = closed_form(th, qd)
        np.testing.assert_allclose(tau2(th, qd, qdd, G_ON), M @ qdd + V + Gv, rtol=0, atol=TOL)


def test_worked_example_in_note():
    """docs/dynamics/01_newton_euler_2link.md 的完整算例：θ2 = 90°，θ̇ = θ̈ = [1, 1]。"""
    np.testing.assert_allclose(tau2(np.radians([0, 90]), [1, 1], [1, 1], G_ON),
                               [15.215, 7.0 / 6.0], rtol=0, atol=TOL)


def test_cross_matches_numpy():
    for a, b in np.random.default_rng(602).normal(size=(20, 2, 3)):
        np.testing.assert_allclose(cross(a, b), np.cross(a, b), atol=1e-14)
