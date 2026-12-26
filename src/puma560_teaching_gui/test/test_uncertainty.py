# -*- coding: utf-8 -*-
"""批次模擬、文獻誤差抽樣與庫倫摩擦的單元測試。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from batch_sim import BatchModel, simulate  # noqa: E402
from puma560_teaching_gui.dynamics.controllers import Controller, pd_gains  # noqa: E402
from puma560_teaching_gui.dynamics.model import PumaDynamics, load_config  # noqa: E402
from puma560_teaching_gui.dynamics.simulate import simulate_tracking  # noqa: E402
from puma560_teaching_gui.dynamics.trajectory import QuinticTrajectory  # noqa: E402

RNG = np.random.default_rng(1101)
START = np.radians([0, -30, 30, 0, 45, 0])
REAL = PumaDynamics()
GAINS = pd_gains(REAL, START, 100.0, 20.0)
FC = np.array(load_config('dynamics_params.yaml')['motors']['break_away_torque'])


def batch(models):
    return BatchModel.from_models(models)


def test_batch_dynamics_match_reference():
    models = [REAL.perturbed(*RNG.uniform(0.8, 1.2, 4)) for _ in range(20)]
    B, (q, v, a) = batch(models), RNG.uniform(-2, 2, (3, 6, 20))
    tau, G, acc, wrist = B.inverse(q, v, a), B.G(q), B.forward(q, v, a), B.wrist(q)
    for i, x in enumerate(models):
        np.testing.assert_allclose(tau[:, i], x.inverse(q[:, i], v[:, i], a[:, i]), atol=1e-11)
        np.testing.assert_allclose(G[:, i], x.G(q[:, i]), atol=1e-11)
        np.testing.assert_allclose(acc[:, i], x.forward(q[:, i], v[:, i], a[:, i]), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(wrist[:, i], x.robot.fk(q[:, i])[:3, 3], atol=1e-14)


@pytest.mark.parametrize('kind', ['P0', 'P1', 'P2'])
def test_batch_tracking_matches_reference(kind):
    hats = [REAL.scaled(0.8), REAL.perturbed(com=1.2, motor=0.9)]
    q0, qf = np.stack([START, START + 0.2], 1), np.stack([START + 0.3, START - 0.4], 1)
    r = simulate(batch([REAL] * 2), batch(hats), kind, *GAINS, q0, qf, 0.3, 0.1, 1e-3, 0.05)
    for i, hat in enumerate(hats):
        ref = simulate_tracking(REAL, Controller(kind, hat, *GAINS, 100, 20),
                                QuinticTrajectory(q0[:, i], qf[:, i], 0.3), 1e-3, 1, 0.1, 0.05).metrics
        for key in ('tip_rms', 'tip_max', 'tip_steady'):
            assert r[key][i] == pytest.approx(ref[key], rel=1e-7, abs=1e-9)
        assert r['joint_rms'][i] == pytest.approx(np.sqrt(np.mean(ref['joint_rms']**2)), rel=1e-7)
        np.testing.assert_allclose(r['tau_max'][:, i], ref['tau_max'], rtol=1e-9)


def test_friction_holds_when_torque_is_below_limit():
    """重力補償只差 5%：殘餘力矩小於摩擦上限，手臂應完全不動；沒有摩擦時會動。"""
    q, hat = START[:, None], batch([REAL.perturbed(mass=0.95)])
    args = (batch([REAL]), hat, 'P1', *GAINS, q, q, 0.1, 0.3, 1e-3, 0.05)
    assert (np.abs(REAL.G(START) - REAL.perturbed(mass=0.95).G(START)) < FC).all()
    assert simulate(*args, fc=FC)['tip_max'][0] < 1e-9
    assert simulate(*args)['tip_max'][0] > 0.1


def test_friction_at_rest_satisfies_static_balance():
    """P0 下垂停住後：Kp·E + λ = G(Θ)，且 |λ| ≤ 摩擦上限。"""
    q = START[:, None]
    r = simulate(batch([REAL]), None, 'P0', *GAINS, q, q, 0.1, 2.0, 1e-3, 0.05, fc=FC)
    qe = r['q_end'][:, 0]
    assert r['end_speed'][0] < 1e-6
    np.testing.assert_allclose(GAINS[0] * (START - qe) + r['friction'][:, 0], REAL.G(qe), atol=1e-6)
    assert (np.abs(r['friction'][:, 0]) <= FC + 1e-12).all()


def test_sliding_friction_opposes_motion_with_full_magnitude():
    """單向運動中摩擦應為 −fc·sign(θ̇)：等同把 P2 的力矩扣掉固定值，與獨立積分結果相同。"""
    from puma560_teaching_gui.dynamics.simulate import rk4_step
    q0, qf, T = START, START + np.array([.5, .5, -.5, .6, .5, -.6]), 0.4
    r = simulate(batch([REAL]), batch([REAL]), 'P2', *GAINS, q0[:, None], qf[:, None], T, -0.2, 1e-3,
                 0.05, fc=0.01 * FC)
    ctrl, tr, q, v = Controller('P2', REAL, *GAINS, 100, 20), QuinticTrajectory(q0, qf, T), q0.copy(), np.zeros(6)
    for k in range(200):
        q, v = rk4_step(REAL, q, v, ctrl(q, v, tr(k * 1e-3)) - 0.01 * FC * np.sign(qf - q0), 1e-3)
    np.testing.assert_allclose(r['q_end'][:, 0], q, atol=2e-5)


def test_samples_stay_within_paper_tolerance():
    import uncertainty_experiments as ex
    models = ex.sample_models('all')
    assert len(models) >= 100
    tol = ex.tolerances()
    for x in models:
        for value, base, t in ((x.m, REAL.m, tol['mass']), (np.array(x.Pc), np.array(REAL.Pc), tol['com']),
                               (np.array([np.diag(I) for I in x.Ic]), np.array([np.diag(I) for I in REAL.Ic]),
                                tol['inertia']), (x.motor_inertia, REAL.motor_inertia, tol['motor'])):
            assert (np.abs(value - base) <= t + 1e-15).all()
    only = ex.sample_models('com')[3]
    np.testing.assert_array_equal(only.m, REAL.m)
    np.testing.assert_array_equal(np.array(only.Pc), np.array(models[3].Pc))


def test_friction_stop_error_of_p1_and_p2():
    """有摩擦時：P2 停住後各軸落後約 fc/Kp；P1 少補減速力矩而前衝，落後較少（圖 13 穩態的成因）。"""
    d = np.array([.5, .5, -.5, .6, .5, -.6])
    lag = {k: ((START + d - simulate(batch([REAL]), batch([REAL]), k, *GAINS, START[:, None], (START + d)[:, None],
                                     1.0, 0.1, 2e-3, 0.05, fc=FC)['q_end'][:, 0]) * np.sign(d)) for k in ('P1', 'P2')}
    np.testing.assert_allclose(lag['P2'], FC / GAINS[0], rtol=0.05)
    assert (lag['P1'] < lag['P2']).all()


def test_wrist_mass_is_constrained_only_in_main_sampling():
    """主要抽樣的 link 4～6 總和在手腕量測誤差內；對照組只差在這三個質量。"""
    import uncertainty_experiments as ex
    w = load_config('dynamics_params.yaml')['wrist_mass']
    main, free = ex.sample_models('all'), ex.sample_models('all_free')
    total = np.array([[x.m[3:].sum() for x in group] for group in (main, free)])
    assert (np.abs(total[0] - w['value']) <= w['tolerance']).all()
    assert (np.abs(total[1] - w['value']) > w['tolerance']).any()
    for a, b in zip(main, free):
        np.testing.assert_array_equal(a.m[:3], b.m[:3])
        np.testing.assert_array_equal(np.array(a.Pc), np.array(b.Pc))
        np.testing.assert_array_equal(a.motor_inertia, b.motor_inertia)
