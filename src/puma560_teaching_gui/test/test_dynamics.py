# -*- coding: utf-8 -*-
"""階段 4 驗收：PUMA560 六軸動力學。

除了內部一致性，另有三個獨立來源：
  1. 位能差分（只用 FK）
  2. SymPy 的 Lagrange 推導（自行建立 DH 轉換，不使用 rne）
  3. Armstrong 1986 附錄的 M（Table A4）與 G（Table A7）公式
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from puma560_teaching_gui.dynamics.model import GRAVITY, PumaDynamics  # noqa: E402
from puma560_teaching_gui.dynamics.simulate import free_swing  # noqa: E402

N = 100


@pytest.fixture(scope='module', params=[True, False], ids=['含馬達慣性', '不含馬達慣性'])
def model(request):
    return PumaDynamics(include_motor_inertia=request.param)


def poses(seed):
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, (N, 6))


def rates(seed):
    return np.random.default_rng(seed).uniform(-2, 2, (N, 6))


def test_mass_matrix_symmetric_positive_definite(model):
    for q in poses(801):
        M = model.M(q)
        assert np.abs(M - M.T).max() < 1e-10
        assert np.linalg.eigvalsh((M + M.T) / 2).min() > 0


def test_decomposition_matches_inverse(model):
    for q, qd, qdd in zip(poses(802), rates(803), rates(804)):
        np.testing.assert_allclose(model.M(q) @ qdd + model.V(q, qd) + model.G(q),
                                   model.inverse(q, qd, qdd), rtol=0, atol=1e-9)


def test_gravity_matches_potential_energy(model):
    h = 1e-5
    for q in poses(805):
        num = [(model.potential_energy(q + h * e) - model.potential_energy(q - h * e)) / (2 * h)
               for e in np.eye(6)]
        np.testing.assert_allclose(model.G(q), num, rtol=0, atol=1e-5)


def test_forward_inverts_inverse(model):
    for q, qd, qdd in zip(poses(806), rates(807), rates(808)):
        back = model.forward(q, qd, model.inverse(q, qd, qdd))
        assert np.linalg.norm(back - qdd) / np.linalg.norm(qdd) < 1e-8


def test_energy_conserved_in_free_swing():
    """τ = 0 擺動 1 秒：能量漂移 < 0.1%，步長減半時漂移下降。

    漂移以「擺動中動能的最大值」為分母，因為位能的零點可任意選，不能拿總能量當分母。
    """
    model = PumaDynamics()
    q0 = np.radians([0, -30, 30, 0, 45, 0])
    drift = []
    for h in (4e-3, 2e-3):
        K, U = free_swing(model, q0, np.zeros(6), 1.0, h)
        E = K + U
        assert K.max() > 1.0          # 確實有明顯的運動
        drift.append(np.abs(E - E[0]).max() / K.max())
    print('能量漂移（步長 4 ms、2 ms）：%.2e、%.2e' % tuple(drift))
    assert drift[0] < 1e-3 and drift[1] < 1e-3
    assert drift[1] < drift[0]


def test_payload_equals_extra_point_mass():
    """併入 link 6 的負載，G 應等於無負載的 G 加上 Jᵀ 算出的負載重力（獨立路徑）。"""
    from puma560_teaching_gui.dynamics.jacobian import static_torque
    base, p = PumaDynamics(), np.array([0.02, -0.01, 0.06])
    loaded = base.with_payload(2.0, p)
    for q in poses(809):
        r = base.robot.fk(q)[:3, :3] @ p
        f = np.array([0, 0, 2.0 * GRAVITY])            # 手臂要向上撐住負載
        np.testing.assert_allclose(loaded.G(q) - base.G(q),
                                   static_torque(q, np.r_[f, np.cross(r, f)]),
                                   rtol=0, atol=1e-9)
        # 動能：½·m·v²，v 由 M 的差值反推
        qd = np.array([0.3, -0.5, 0.7, 1.1, -0.9, 0.4])
        h = 1e-6
        pos = lambda x: (base.robot.fk(x) @ np.r_[p, 1])[:3]   # noqa: E731
        v = (pos(q + h * qd) - pos(q - h * qd)) / (2 * h)
        assert 0.5 * qd @ (loaded.M(q) - base.M(q)) @ qd == pytest.approx(v @ v, abs=1e-7)


# ---------------------------------------------------------------------
# SymPy Lagrange：前三軸可動，後三軸鎖住但質量計入
# ---------------------------------------------------------------------
def test_first_three_axes_match_lagrange():
    sp = pytest.importorskip('sympy')
    model = PumaDynamics(include_motor_inertia=False)
    wrist = np.radians([40, 45, -20])
    q = sp.symbols('q1:4')
    qd = sp.symbols('v1:4')
    qdd = sp.symbols('a1:4')
    ang = list(q) + [sp.Float(w, 30) for w in wrist]

    T, K, U = sp.eye(4), 0, 0
    w = sp.zeros(3, 1)                              # ⁱω_i
    for i, row in enumerate(model.robot.params.rows):
        # 用精確的 cos/sin（α 只有 0、±90°）
        ca, sa = sp.Integer(round(math.cos(row.alpha))), sp.Integer(round(math.sin(row.alpha)))
        c, s = sp.cos(ang[i]), sp.sin(ang[i])
        A = sp.Matrix([[c, -s, 0, row.a], [s * ca, c * ca, -sa, -sa * row.d],
                       [s * sa, c * sa, ca, ca * row.d], [0, 0, 0, 1]])
        T = T * A
        w = A[:3, :3].T * w + sp.Matrix([0, 0, qd[i] if i < 3 else 0])
        p = (T * sp.Matrix(list(model.Pc[i]) + [1]))[:3, 0]
        v = p.jacobian(q) * sp.Matrix(qd)           # 線速度直接對位置微分
        K += model.m[i] * v.dot(v) / 2 + (w.T * sp.Matrix(model.Ic[i]) * w)[0] / 2
        U += model.m[i] * GRAVITY * p[2]
    L = K - U
    tau = []
    for k in range(3):
        dv = sp.diff(L, qd[k])
        tau.append(sum(sp.diff(dv, q[j]) * qd[j] + sp.diff(dv, qd[j]) * qdd[j] for j in range(3))
                   - sp.diff(L, q[k]))
    f = sp.lambdify([q, qd, qdd], tau, 'numpy', cse=True)

    err = 0.0
    for a, b, c in zip(poses(810), rates(811), rates(812)):
        ne = model.inverse(np.r_[a[:3], wrist], np.r_[b[:3], 0, 0, 0], np.r_[c[:3], 0, 0, 0])
        err = max(err, np.abs(ne[:3] - np.array(f(a[:3], b[:3], c[:3]), dtype=float)).max())
    print('Lagrange 與 Newton–Euler 最大差 %.2e N·m' % err)
    assert err < 1e-8


# ---------------------------------------------------------------------
# Armstrong 1986 附錄公式
# ---------------------------------------------------------------------
def armstrong(model, q):
    """論文 Table A2（常數）、A4（M）、A7（G），角度與正負號已換成本專案慣例。

    尺寸用本專案的值；質心換回論文座標系（ry3 變號、rz2 扣掉 d2）。
    Table A2 的 I3、I8 印刷時各漏一個「+」（分行處），此處補上。
    """
    r = model.robot
    m1, m2, m3, m4, m5, m6 = model.m
    d2, d3, d4, a2, a3 = 0.2435, r.d3 - 0.2435, r.d4, r.a2, -r.a3
    rx2, ry2, rz2 = model.Pc[1] - [0, 0, d2]
    ry3, rz3 = -model.Pc[2][1], model.Pc[2][2]
    rz4, rz6 = model.Pc[3][2], model.Pc[5][2]
    X, Y, Z = (np.array([I[k, k] for I in model.Ic]) for k in range(3))
    w = m4 + m5 + m6
    D = d2 + d3
    I = {   # noqa: E741
        1: Z[0] + m2 * d2**2 + w * a3**2 + m2 * rz2**2 + (m3 + w) * D**2 + X[1] + Y[2]
        + 2 * m2 * d2 * rz2 + m2 * ry2**2 + m3 * rz3**2 + 2 * m3 * D * rz3 + Z[3] + Y[4] + Z[5],
        2: Z[1] + m2 * (rx2**2 + ry2**2) + (m3 + w) * a2**2,
        3: -X[1] + Y[1] + (m3 + w) * a2**2 + m2 * rx2**2 - m2 * ry2**2,
        4: m2 * rx2 * (d2 + rz2) + m3 * a2 * rz3 + (m3 + w) * a2 * D,
        5: -m3 * a2 * ry3 + w * a2 * d4 + m4 * a2 * rz4,
        6: Z[2] + m3 * ry3**2 + m4 * a3**2 + m4 * (d4 + rz4)**2 + Y[3] + m5 * a3**2 + m5 * d4**2
        + Z[4] + m6 * a3**2 + m6 * d4**2 + m6 * rz6**2 + X[5],
        7: m3 * ry3**2 + X[2] - Y[2] + m4 * rz4**2 + 2 * m4 * d4 * rz4 + w * (d4**2 - a3**2)
        + Y[3] - Z[3] + Z[4] - Y[4] + m6 * rz6**2 - Z[5] + X[5],
        8: -m4 * D * (d4 + rz4) - (m5 + m6) * D * d4 + m3 * ry3 * rz3 + m3 * D * ry3,
        9: m2 * ry2 * (d2 + rz2),
        10: 2 * m4 * a3 * rz4 + 2 * w * a3 * d4,
        11: -2 * m2 * rx2 * ry2,
        12: w * a2 * a3, 13: w * a3 * D, 14: Z[3] + Y[4] + Z[5],
        15: m6 * d4 * rz6, 16: m6 * a2 * rz6, 17: Z[4] + X[5] + m6 * rz6**2, 18: m6 * D * rz6,
        19: Y[3] - X[3] + Z[4] - Y[4] + m6 * rz6**2 + X[5] - Z[5],
        20: Y[4] - X[4] - m6 * rz6**2 + Z[5] - X[5],
        21: X[3] - Y[3] + X[4] - Z[4], 22: m6 * a3 * rz6, 23: Z[5]}
    g = GRAVITY
    g1 = -g * ((m3 + w) * a2 + m2 * rx2)
    g2 = g * (m3 * ry3 - w * d4 - m4 * rz4)
    g3, g4, g5 = g * m2 * ry2, -g * w * a3, -g * m6 * rz6

    t2, t3, t4, t5 = q[1], q[2] + math.pi, q[3] + math.pi, -q[4]
    S2, C2, S3, C3 = math.sin(t2), math.cos(t2), math.sin(t3), math.cos(t3)
    S23, C23 = math.sin(t2 + t3), math.cos(t2 + t3)
    S4, C4, S5, C5 = math.sin(t4), math.cos(t4), math.sin(t5), math.cos(t5)
    A = np.zeros((6, 6))
    A[0, 0] = (I[1] + I[3] * C2**2 + I[7] * S23**2 + I[10] * S23 * C23 + I[11] * S2 * C2
               + I[20] * (S5**2 * (S23**2 * (1 + C4**2) - 1) - 2 * S23 * C23 * C4 * S5 * C5)
               + I[21] * S23**2 * C4**2
               + 2 * (I[5] * C2 * S23 + I[12] * C2 * C23 + I[15] * (S23**2 * C5 + S23 * C23 * C4 * S5)
                      + I[16] * C2 * (S23 * C5 + C23 * C4 * S5) + I[18] * S4 * S5
                      + I[22] * (S23 * C23 * C5 + C23**2 * C4 * S5)))
    common = (I[8] * C23 + I[13] * S23 - I[15] * C23 * S4 * S5 + I[18] * (S23 * C4 * S5 - C23 * C5)
              + I[19] * S23 * S4 * C4 + I[20] * S4 * (S23 * C4 * C5**2 + C23 * S5 * C5)
              + I[22] * S23 * S4 * S5)
    A[0, 1] = I[4] * S2 + I[9] * C2 + I[16] * S2 * S4 * S5 + common
    A[0, 2] = common
    A[0, 3] = (I[14] * C23 + I[15] * S23 * C4 * S5 + I[16] * C2 * C4 * S5 + I[18] * C23 * S4 * S5
               - I[20] * (S23 * C4 * S5 * C5 + C23 * S5**2) + I[22] * C23 * C4 * S5)
    A[0, 4] = (I[15] * S23 * S4 * C5 + I[16] * C2 * S4 * C5 + I[17] * S23 * S4
               + I[18] * (S23 * S5 - C23 * C4 * C5) + I[22] * C23 * S4 * C5)
    A[0, 5] = I[23] * (C23 * C5 - S23 * C4 * S5)
    A[2, 2] = (I[6] + I[20] * S4**2 * S5**2 + I[21] * S4**2
               + 2 * (I[15] * C5 + I[22] * C4 * S5))
    e = I[5] * S3 + I[12] * C3 + I[16] * (S3 * C5 + C3 * C4 * S5)
    A[1, 1] = I[2] + A[2, 2] + 2 * e
    A[1, 2] = A[2, 2] + e
    A[2, 3] = -I[15] * S4 * S5 + I[20] * S4 * S5 * C5
    A[1, 3] = A[2, 3] - I[16] * S3 * S4 * S5
    A[2, 4] = I[15] * C4 * C5 + I[17] * C4 + I[22] * S5
    A[1, 4] = A[2, 4] + I[16] * (C3 * S5 + S3 * C4 * C5)
    A[1, 5] = A[2, 5] = I[23] * S4 * S5
    A[3, 3] = I[14] - I[20] * S5**2
    A[3, 5] = I[23] * C5
    A[4, 4], A[5, 5] = I[17], I[23]
    A = A + np.triu(A, 1).T
    if model.include_motor_inertia:
        A = A + np.diag(model.motor_inertia)
    G3 = g2 * S23 + g4 * C23 + g5 * (S23 * C5 + C23 * C4 * S5)
    G = np.array([0, g1 * C2 + g3 * S2 + G3, G3, -g5 * S23 * S4 * S5,
                  g5 * (C23 * S5 + S23 * C4 * C5), 0])
    flip = np.array([1, 1, 1, 1, -1, 1])            # θ5 與論文反號
    return flip[:, None] * A * flip, flip * G, I, (g1, g2, g3, g4, g5)


def test_matches_armstrong_gravity(model):
    for q in poses(813):
        np.testing.assert_allclose(model.G(q), armstrong(model, q)[1], rtol=0, atol=1e-9)


def test_matches_armstrong_mass_matrix(model):
    err = np.max([np.abs(model.M(q) - armstrong(model, q)[0]) for q in poses(814)], axis=0)
    print('與論文 Table A4 各元素最大差：\n', np.array2string(err, precision=1))
    assert err.max() < 1e-9


def test_constants_match_table_a3():
    """用論文的尺寸代入，常數應與 Table A3 印出的值相符（容許值就是論文標示的誤差）。

    I1、I3 不列入：把論文 Table 4～6 代入論文 Table A2 的公式，得到 1.553、1.602，
    而 Table A3 印的是 1.43、1.38，論文本身前後不一致。其餘 21 個與 5 個重力常數都相符。
    詳見 docs/dynamics/02_parameters.md 第 5 節。
    """
    model = PumaDynamics()
    model.robot.a3, model.robot.d3, model.robot.d4 = 0.0203, 0.1501, 0.4331
    _, _, I, g = armstrong(model, np.zeros(6))   # noqa: E741
    table = {2: (1.75, .07), 4: (.690, .020), 5: (.372, .031), 6: (.333, .016),
             7: (.298, .029), 8: (-.134, .014), 9: (.0238, .0120), 10: (-.0213, .0022),
             11: (-.0142, .0070), 12: (-.0110, .0011), 13: (-3.79e-3, .90e-3),
             14: (1.64e-3, .07e-3), 15: (1.25e-3, .30e-3), 16: (1.24e-3, .30e-3),
             17: (6.42e-4, 3.0e-4), 18: (4.31e-4, 1.3e-4), 19: (3.0e-4, 14e-4),
             20: (-2.02e-4, 8.0e-4), 21: (-1.0e-4, 6.0e-4), 22: (-5.8e-5, 1.5e-5),
             23: (4.0e-5, 2.0e-5)}
    for k, (v, tol) in table.items():
        assert abs(I[k] - v) < tol, (k, I[k], v)
    for got, (v, tol) in zip(g, [(-37.2, .5), (-8.44, .20), (1.02, .50), (.249, .025),
                                 (-.0282, .0056)]):
        assert abs(got - v) < tol
    assert I[1] == pytest.approx(1.553, abs=1e-3) and I[3] == pytest.approx(1.602, abs=1e-3)
