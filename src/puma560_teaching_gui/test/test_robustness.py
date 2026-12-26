# -*- coding: utf-8 -*-
"""穩健性實驗（scripts/robustness_experiments.py）的單元測試。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from puma560_teaching_gui.dynamics.model import PumaDynamics  # noqa: E402

RNG = np.random.default_rng(1001)


@pytest.fixture(scope='module')
def model():
    return PumaDynamics()


@pytest.mark.parametrize('name', ['mass', 'com', 'inertia', 'motor'])
def test_only_the_named_parameter_changes(model, name):
    new = model.perturbed(**{name: 1.2})
    for key, attr in (('mass', 'm'), ('com', 'Pc'), ('inertia', 'Ic'), ('motor', 'motor_inertia')):
        old = np.array(getattr(model, attr))
        np.testing.assert_allclose(np.array(getattr(new, attr)), old * (1.2 if key == name else 1.0),
                                   rtol=1e-15)


def test_mass_and_inertia_together_equal_scaled(model):
    a, b = model.perturbed(mass=0.8, inertia=0.8), model.scaled(0.8)
    for _ in range(20):
        q, qd, qdd = RNG.uniform(-2, 2, (3, 6))
        np.testing.assert_allclose(a.inverse(q, qd, qdd), b.inverse(q, qd, qdd), atol=1e-12)


def test_inertia_errors_do_not_change_gravity(model):
    """P1 只用到 G，所以這兩類誤差下 P1 與模型正確時完全相同，實驗腳本不重跑。"""
    for name in ('inertia', 'motor'):
        hat = model.perturbed(**{name: 1.2})
        for _ in range(20):
            q = RNG.uniform(-3, 3, 6)
            np.testing.assert_array_equal(hat.G(q), model.G(q))


def test_random_trajectories_are_reproducible_and_valid():
    pytest.importorskip('xacro')
    from puma560_teaching_gui.self_collision import SelfCollision
    import robustness_experiments as ex
    collision = SelfCollision.from_package()
    trajs, _ = ex.make_trajectories(5, collision)
    again, _ = ex.make_trajectories(5, collision)
    np.testing.assert_array_equal(np.array(trajs), np.array(again))
    lim = ex.real_limits()
    for q0, qf in trajs:
        for q in (q0, qf):
            assert (q >= lim[:, 0]).all() and (q <= lim[:, 1]).all()
        assert ex.QuinticTrajectory(q0, qf, ex.DURATION).peak_velocity().max() <= 3.0
