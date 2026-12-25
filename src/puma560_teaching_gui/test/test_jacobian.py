# -*- coding: utf-8 -*-
"""階段 1 驗收：速度 Jacobian、奇異點、靜力。"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from puma560_teaching_gui.dynamics.jacobian import (  # noqa: E402
    jacobian, singularity_factors, static_torque)
from puma560_teaching_gui.puma560_kinematics import Puma560, load_dh_params  # noqa: E402

H = 1e-6   # 中央差分步長（rad）


@pytest.fixture(scope='module')
def robot():
    return Puma560(load_dh_params())


def random_poses(n, seed):
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, (n, 6))


def numeric_jacobian(robot, q):
    """只用 FK 做中央差分：線速度取自 P，角速度取自 Ṙ·Rᵀ（反對稱矩陣）。"""
    J = np.empty((6, 6))
    R = robot.fk(q)[:3, :3]
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = H
        dT = (robot.fk(q + dq) - robot.fk(q - dq)) / (2 * H)
        S = dT[:3, :3] @ R.T
        J[:3, i] = dT[:3, 3]
        J[3:, i] = [S[2, 1], S[0, 2], S[1, 0]]
    return J


def test_matches_fk_central_difference(robot):
    """100 組隨機姿態，與 FK 中央差分的最大誤差 < 1e-6。"""
    err = max(np.abs(jacobian(q, robot) - numeric_jacobian(robot, q)).max()
              for q in random_poses(100, 501))
    print('Jacobian 與中央差分的最大誤差 %.2e' % err)
    assert err < 1e-6


def test_det_exercise_pose():
    """練習題姿態 det(⁰J) ≈ −0.046372（計畫給到 6 位小數）。"""
    det = np.linalg.det(jacobian(np.radians([60, -30, 30, 40, 45, -20])))
    assert det == pytest.approx(-0.046372, abs=5e-7)


def test_det_wrist_singular():
    """θ5 = 0：手腕奇異。"""
    q = np.radians([30, -20, 40, 50, 0, -30])
    assert abs(np.linalg.det(jacobian(q))) < 1e-12
    f = singularity_factors(q)
    assert f.wrist == 0.0
    assert abs(f.elbow) > 0.1 and abs(f.shoulder) > 0.1


def test_det_equals_product_of_factors(robot):
    """det(⁰J) = −a2·手腕·手肘·肩部，含正負號。"""
    for q in random_poses(100, 502):
        f = singularity_factors(q, robot)
        assert np.linalg.det(jacobian(q, robot)) == pytest.approx(
            -robot.a2 * f.wrist * f.elbow * f.shoulder, abs=1e-12)


def test_elbow_and_shoulder_singular(robot):
    """解析求出手肘、肩部奇異姿態，det 應為 0，且只有對應的因子為 0。"""
    # 手肘：a3·s3 + d4·c3 = 0
    q = np.radians([20, -40, 0, 30, 60, 10])
    q[2] = math.atan2(-robot.d4, robot.a3)
    f = singularity_factors(q, robot)
    assert abs(np.linalg.det(jacobian(q, robot))) < 1e-12
    assert abs(f.elbow) < 1e-12 and abs(f.wrist) > 0.1 and abs(f.shoulder) > 0.1

    # 肩部：A·c2 − B·s2 = 0，A = a2 + a3·c3 − d4·s3，B = a3·s3 + d4·c3
    q = np.radians([20, 0, 30, 30, 60, 10])
    s3, c3 = math.sin(q[2]), math.cos(q[2])
    q[1] = math.atan2(robot.a2 + robot.a3 * c3 - robot.d4 * s3,
                      robot.a3 * s3 + robot.d4 * c3)
    f = singularity_factors(q, robot)
    assert abs(np.linalg.det(jacobian(q, robot))) < 1e-12
    assert abs(f.shoulder) < 1e-12 and abs(f.wrist) > 0.1 and abs(f.elbow) > 0.1


def test_static_torque_virtual_work(robot):
    """虛功原理：τ·θ̇ = f·v + n·ω，右邊的 v、ω 只由 FK 差分取得，不使用 jacobian()。"""
    rng = np.random.default_rng(503)
    for q in random_poses(100, 504):
        F, qd = rng.uniform(-10, 10, 6), rng.uniform(-1, 1, 6)
        dT = (robot.fk(q + H * qd) - robot.fk(q - H * qd)) / (2 * H)
        S = dT[:3, :3] @ robot.fk(q)[:3, :3].T
        power = F[:3] @ dT[:3, 3] + F[3:] @ [S[2, 1], S[0, 2], S[1, 0]]
        assert static_torque(q, F, robot) @ qd == pytest.approx(power, abs=1e-6)


def test_static_torque_rejects_wrong_size():
    with pytest.raises(ValueError):
        static_torque(np.zeros(6), [0, 0, 1])
