# -*- coding: utf-8 -*-
"""自我碰撞檢查：外形來自 URDF，碰撞判斷與獨立的線性規劃方法比較，座標與 FK 比較。"""
import os
import sys

import numpy as np
import pytest
from scipy.optimize import linprog

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
pytest.importorskip('xacro')
pytest.importorskip('ament_index_python')
from puma560_teaching_gui.dynamics.model import load_config  # noqa: E402
from puma560_teaching_gui.puma560_kinematics import Puma560  # noqa: E402
from puma560_teaching_gui.self_collision import SelfCollision, convex_distance  # noqa: E402

EX = np.radians([60, -30, 30, 40, 45, -20])


@pytest.fixture(scope='module')
def model():
    return SelfCollision.from_package()


def separable(A, B):
    """存在平面把兩組點分開（與 GJK 無關的判斷方法）。"""
    M = np.vstack([np.c_[-A, np.ones(len(A))], np.c_[B, -np.ones(len(B))]])
    return linprog(np.zeros(4), A_ub=M, b_ub=-np.ones(len(M)), bounds=[(None, None)] * 4).status == 0


def test_gjk_matches_linear_programming(model):
    rng, n, hits = np.random.default_rng(5), 0, 0
    folded = [np.radians([0, -60, t, 0, b, 0]) for t in range(70, 110, 8) for b in (0, 45, 90)]
    for q in list(rng.uniform(-np.pi, np.pi, (25, 6))) + folded:
        placed = [[p @ T[:3, :3].T + T[:3, 3] for p, r, _, _ in items if r == 0]
                  for T, items in zip(model._transforms(q), model.shapes)]
        for i in range(2, 7):
            for A in placed[i]:
                for B in (b for items in placed[:i - 1] for b in items):
                    if np.linalg.norm(A.mean(axis=0) - B.mean(axis=0)) < 0.4:
                        overlap = convex_distance(A, B) == 0
                        assert overlap != separable(A, B)
                        n, hits = n + 1, hits + overlap
    assert n > 200 and hits > 20


def test_known_distance():
    cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    assert convex_distance(cube, cube + [3, 0, 0], margin=9) == pytest.approx(2)
    assert convex_distance(cube, cube + [2, 2, 0], margin=9) == pytest.approx(np.sqrt(2))
    assert convex_distance(cube, cube + 0.5) == 0


def test_frames_match_fk(model):
    for q in np.random.default_rng(1).uniform(-np.pi, np.pi, (20, 6)):
        np.testing.assert_allclose(model._transforms(q)[-1], Puma560().fk(q), atol=1e-12)


def test_teaching_poses_and_ik_solutions(model):
    """教學與實驗用的姿態不可碰撞；練習題的 8 組解中，第 3～6 組上臂會撞機身。"""
    cfg = load_config('simulation_params.yaml')['trajectory']
    a, b = np.radians(cfg['start_deg']), np.radians(cfg['end_deg'])
    for q in ([0] * 6, [30, -20, 40, 50, 0, -30], [0, -30, 30, 0, 45, 0], [0, -30, 120, 0, 45, 0]):
        assert model.check(np.radians(q)) is None
    assert model.on_path(a + (b - a) * np.linspace(0, 1, 200)[:, None]) is None
    sols = [s.q for s in Puma560().ik(Puma560().fk(EX)).solutions]
    assert [i + 1 for i, q in enumerate(sols) if model.check(q)] == [3, 4, 5, 6]
    assert model.describe(sols[2]) == '上臂碰到機身'
    line = np.linspace(0, 1, 300)[:, None]
    for start in (EX, a):                    # 從教學用的起點走到其餘各組解，途中都不可碰撞
        for k in (0, 1, 6, 7):
            assert model.on_path(start + (sols[k] - start) * line) is None
    assert model.on_path(EX + (sols[2] - EX) * line)[0] > 0
