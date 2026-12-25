# -*- coding: utf-8 -*-
"""階段 6：控制器與追蹤模擬的單元測試（完整實驗與驗收在 scripts/control_experiments.py）。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from puma560_teaching_gui.dynamics.controllers import KINDS, Controller, pd_gains  # noqa: E402
from puma560_teaching_gui.dynamics.model import PumaDynamics  # noqa: E402
from puma560_teaching_gui.dynamics.simulate import simulate_tracking  # noqa: E402
from puma560_teaching_gui.dynamics.trajectory import QuinticTrajectory  # noqa: E402

Q0 = np.radians([0, -30, 30, 0, 45, 0])
RNG = np.random.default_rng(901)


@pytest.fixture(scope='module')
def model():
    return PumaDynamics()


def make(kind, model, hat=None):
    return Controller(kind, hat or model, *pd_gains(model, Q0, 100, 20), 100, 20)


def test_control_laws(model):
    """逐一與計畫中的公式比對（用 M、V、G 分開算，不走 inverse）。"""
    hat = model.scaled(1.2)
    Mii = np.diag(model.M(Q0))
    for _ in range(20):
        q, qd, qr, vr, ar = RNG.uniform(-1, 1, (5, 6))
        E, Ed = qr - q, vr - qd
        p0 = 100 * Mii * E + 20 * Mii * Ed
        expect = {'P0': p0, 'P1': p0 + hat.G(qr),
                  'P2': p0 + hat.M(qr) @ ar + hat.V(qr, vr) + hat.G(qr),
                  'P3': hat.M(q) @ (ar + 20 * Ed + 100 * E) + hat.V(q, qd) + hat.G(q)}
        for kind in KINDS:
            np.testing.assert_allclose(make(kind, model, hat)(q, qd, (qr, vr, ar)), expect[kind],
                                       rtol=0, atol=1e-9)


def test_scaled_model_keeps_motor_inertia_and_com(model):
    hat, q = model.scaled(0.8), RNG.uniform(-1, 1, 6)
    np.testing.assert_allclose(hat.G(q), 0.8 * model.G(q), atol=1e-12)
    motor = np.diag(model.motor_inertia)
    np.testing.assert_allclose(hat.M(q) - motor, 0.8 * (model.M(q) - motor), atol=1e-12)


def test_perfect_gravity_feedforward_holds_still(model):
    """目標靜止時，P1、P2、P3 應完全不動；P0 會下垂。"""
    hold = QuinticTrajectory(Q0, Q0, 0.1)
    err = {k: simulate_tracking(model, make(k, model), hold, 1e-3, 1, 0.1, 0.05).metrics['tip_max']
           for k in KINDS}
    assert max(err['P1'], err['P2'], err['P3']) < 1e-9
    assert err['P0'] > 1.0


def test_steady_state_satisfies_static_balance(model):
    """停穩後 Kp·E + Ĝ(Θ_d) = G_真實(Θ)：與動態模擬無關的靜力平衡，負載也適用。"""
    real = model.with_payload(1.0, [0, 0, 0.06])
    c = make('P1', model)
    r = simulate_tracking(real, c, QuinticTrajectory(Q0, Q0, 0.1), 2e-3, 1, 2.4, 0.2)
    residual = c.Kp * (r.q_des[-1] - r.q[-1]) + model.G(r.q_des[-1]) - real.G(r.q[-1])
    assert np.abs(residual).max() < 1e-5


def test_unknown_controller_rejected(model):
    with pytest.raises(ValueError):
        make('P9', model)
