# -*- coding: utf-8 -*-
"""階段 5 驗收：五次多項式軌跡。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from puma560_teaching_gui.dynamics.trajectory import QuinticTrajectory  # noqa: E402

Q0 = np.radians([0, -30, 30, 0, 45, 0])
QF = np.radians([60, -60, 60, 40, 60, -20])


@pytest.mark.parametrize('T', [1.0, 2.0])
def test_boundary_conditions(T):
    tr = QuinticTrajectory(Q0, QF, T)
    for t, target in ((0.0, Q0), (T, QF), (T + 1, QF), (-1, Q0)):
        q, qd, qdd = tr(t)
        np.testing.assert_allclose(q, target, atol=1e-14)
        np.testing.assert_allclose(np.r_[qd, qdd], 0, atol=1e-12)


def test_derivatives_are_consistent():
    tr, h = QuinticTrajectory(Q0, QF, 2.0), 1e-5
    for t in np.linspace(0.1, 1.9, 19):
        np.testing.assert_allclose(tr(t)[1], (tr(t + h)[0] - tr(t - h)[0]) / (2 * h), atol=1e-8)
        np.testing.assert_allclose(tr(t)[2], (tr(t + h)[1] - tr(t - h)[1]) / (2 * h), atol=1e-8)


def test_peak_velocity():
    tr = QuinticTrajectory(Q0, QF, 2.0)
    v = np.max([np.abs(tr(t)[1]) for t in np.linspace(0, 2, 2001)], axis=0)
    np.testing.assert_allclose(v, tr.peak_velocity(), atol=1e-9)


def test_halving_duration_scales_torque_terms():
    """時間減半：同一路徑位置的慣性項、速度項變 4 倍，重力項不變。"""
    from puma560_teaching_gui.dynamics.model import PumaDynamics
    model, slow, fast = PumaDynamics(), QuinticTrajectory(Q0, QF, 2.0), QuinticTrajectory(Q0, QF, 1.0)
    for s in np.linspace(0, 1, 41):
        (q2, v2, a2), (q1, v1, a1) = slow(2.0 * s), fast(1.0 * s)
        np.testing.assert_allclose(q1, q2, atol=1e-14)
        np.testing.assert_allclose(model.M(q1) @ a1, 4 * model.M(q2) @ a2, atol=1e-10)
        np.testing.assert_allclose(model.V(q1, v1), 4 * model.V(q2, v2), atol=1e-10)
        np.testing.assert_allclose(model.G(q1), model.G(q2), atol=1e-10)


def test_rejects_non_positive_duration():
    with pytest.raises(ValueError):
        QuinticTrajectory(Q0, QF, 0)
