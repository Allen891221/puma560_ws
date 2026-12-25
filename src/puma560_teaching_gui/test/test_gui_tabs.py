# -*- coding: utf-8 -*-
"""階段 7：GUI 分頁（離屏執行，不需要 Gazebo）。沒有 source ROS 時略過。"""
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip('rclpy')
pytest.importorskip('PyQt5')
from gui_harness import make_window, wait_until  # noqa: E402
from puma560_teaching_gui.dynamics.jacobian import (  # noqa: E402
    jacobian, near_singularities, static_torque)
from puma560_teaching_gui.dynamics.model import PumaDynamics  # noqa: E402
from puma560_teaching_gui.dynamics_tabs import MAX_JOINT_SPEED  # noqa: E402

EX = [60, -30, 30, 40, 45, -20]


@pytest.fixture(scope='module')
def gui():
    return make_window()


@pytest.fixture
def win(gui):
    _, w, node = gui
    w.reset()
    node.sent.clear()
    return w


def table(t):
    return np.array([[float(t.item(r, c).text()) for c in range(t.columnCount())]
                     for r in range(t.rowCount())])


# ---- 既有功能 ----
def test_existing_presets_ik_and_reset(win):
    win.set_q(EX)
    np.testing.assert_allclose(win.node.sent[-1], np.radians(EX), atol=1e-15)
    win.solve_ik()
    assert len(win.ik_result.solutions) == 8
    T = win.robot.fk(win.q_rad())
    for r in range(8):
        win._on_ik_row(r, 0)
        np.testing.assert_allclose(win.robot.fk(win.node.sent[-1]), T, atol=1e-9)
        assert win.ik_table.item(r, 0).text().startswith('★')
    win.sliders[0].setValue(123)
    assert win.q_deg[0] == 12.3 and win.spins[0].value() == 12.3
    win.reset()
    assert win.q_deg == [0.0] * 6 and win.ik_result is None
    assert all(win.ik_table.item(r, c).text() == ''
               for r in range(8) for c in range(win.ik_table.columnCount()))


# ---- 7A ----
def test_jacobian_tab_matches_core(win):
    win.set_q(EX)
    q = np.radians(EX)
    np.testing.assert_allclose(table(win.jac_tab.J_table), jacobian(q), atol=5.1e-5)
    assert '-0.046372' in win.jac_tab.det_lab.text()
    assert '正常' in win.jac_tab.state_lab.text()
    F = [10, -5, 20, 1, 2, -3]
    for sp, v in zip(win.jac_tab.F_spins, F):
        sp.setValue(v)
    np.testing.assert_allclose(table(win.jac_tab.tau_table)[0], static_torque(q, F), atol=5.1e-5)
    win.jac_tab.clear_force()
    assert not table(win.jac_tab.tau_table).any()


def test_singularity_kind_and_lost_direction():
    """三種奇異的分類，以及說明文字所說「失去的方向」確實動不了。"""
    from puma560_teaching_gui.puma560_kinematics import Puma560
    rb = Puma560()

    def axes(q):
        T, Z, P = np.eye(4), [], []
        for Ti in rb.link_transforms(q):
            T = T @ Ti
            Z.append(T[:3, 2])
            P.append(T[:3, 3])
        return Z, P

    def kinds(q):
        return [k for k, _ in near_singularities(q, rb)]

    q = np.radians([30, -20, 40, 50, 0, -30])
    assert kinds(q) == ['wrist']
    Z, _ = axes(q)
    assert np.abs(np.cross(Z[3], Z[4]) @ jacobian(q)[3:, 3:]).max() < 1e-12

    q = np.radians([30, -20, 0, 50, 45, -30])
    q[2] = np.arctan2(-rb.d4, rb.a3)                      # a3·s3 + d4·c3 = 0
    assert kinds(q) == ['elbow']
    Z, P = axes(q)
    u = P[5] - P[1]
    u = u - (u @ Z[1]) * Z[1]                             # 關節 2 軸到腕心（垂直於軸）
    # 關節 2、3 推不動；關節 1 因 d3 ≠ 0 仍有一點分量，所以說明文字只提關節 2、3
    assert np.abs(u @ jacobian(q)[:3, 1:3]).max() < 1e-12
    assert abs(np.linalg.det(jacobian(q))) < 1e-12
    q = np.radians([30, 0, 40, 50, 45, -30])
    r3 = q[2]
    # a2·c2 + a3·c23 − d4·s23 = 0，展開成 A·c2 + B·s2 = 0
    A = rb.a2 + rb.a3 * np.cos(r3) - rb.d4 * np.sin(r3)
    B = -rb.a3 * np.sin(r3) - rb.d4 * np.cos(r3)
    q[1] = np.arctan2(-A, B)
    assert kinds(q) == ['shoulder']
    Z, _ = axes(q)
    assert np.abs(Z[1] @ jacobian(q)[:3]).max() < 1e-12


# ---- 7B ----
def test_dynamics_tab_matches_core(win):
    tab, q = win.dyn_tab, np.radians(EX)
    win.set_q(EX)
    base = PumaDynamics()
    try:
        for mass, motor in [(0.0, True), (2.0, True), (1.5, False)]:
            tab.payload_spin.setValue(mass)
            tab.motor_check.setChecked(motor)
            b = base if motor else PumaDynamics(include_motor_inertia=False)
            m = b.with_payload(mass, [0, 0, 0.06])
            np.testing.assert_allclose(table(tab.M_table), m.M(q), atol=5.1e-5)
            np.testing.assert_allclose(table(tab.G_table), [b.G(q), m.G(q), m.G(q) - b.G(q)],
                                       atol=5.1e-4)
    finally:
        tab.payload_spin.setValue(0.0)
        tab.motor_check.setChecked(True)


def test_ik_table_gravity_columns(win):
    win.set_q(EX)
    win.solve_ik()
    G = np.array([PumaDynamics().G(s.q) for s in win.ik_result.solutions])
    shown = [[float(win.ik_table.item(r, c).text()) for c in (9, 10)] for r in range(8)]
    np.testing.assert_allclose(shown, G[:, 1:3], atol=5.1e-3)
    assert len(set(np.round(G[:, 1], 6))) == 4      # 末端相同，關節 2 的重力力矩有 4 種


def test_ik_table_text_not_truncated(gui, win):
    """加了 G2、G3 兩欄後，預設視窗大小下每一格仍要完整顯示。"""
    app = gui[0]
    win.resize(1350, 860)
    win.show()
    win.tabs.setCurrentIndex(1)
    win.set_q(EX)
    win.solve_ik()
    app.processEvents()
    t = win.ik_table
    margin = 2 * (t.style().pixelMetric(t.style().PM_FocusFrameHMargin) + 1)
    fm = t.fontMetrics()
    bad = [(r, c) for r in range(8) for c in range(t.columnCount())
           if fm.horizontalAdvance(t.item(r, c).text()) + margin >= t.columnWidth(c)]
    win.hide()
    assert not bad


def test_every_page_fits_without_scrolling(gui, win):
    """預設視窗大小下，每個分頁（含展開的 ⁰₆T 輸入區）都不必捲動。"""
    app = gui[0]
    win.resize(1350, 860)
    win.show()
    win.ik_in_toggle.setChecked(True)
    left = {}
    for k in range(win.tabs.count()):
        win.tabs.setCurrentIndex(k)
        app.processEvents()
        page = win.tabs.widget(k)
        if hasattr(page, 'verticalScrollBar'):
            left[win.tabs.tabText(k)] = page.verticalScrollBar().maximum()
    size = win.width(), win.height()
    win.ik_in_toggle.setChecked(False)
    win.hide()
    assert size == (1350, 860) and len(left) == 5 and not any(left.values()), left


# ---- 7C ----
def test_speed_limit_matches_urdf():
    p = os.path.join(os.path.dirname(__file__), '..', '..', 'puma560_description', 'urdf',
                     'puma560.urdf.xacro')
    with open(p, encoding='utf-8') as f:
        assert set(re.findall(r'velocity="([\d.]+)"', f.read())) == {'%.1f' % MAX_JOINT_SPEED}


def test_too_fast_is_refused_and_compute_can_stop(gui, win):
    app, tab = gui[0], win.ctrl_tab
    assert tab.goal_combo.findText('IK 解 1') < 0      # reset 後不留舊的 IK 終點
    win.set_q([-90, 0, 0, 0, 0, 0])
    k = tab.goal_combo.findText('階段 5 的軌跡終點')
    tab.goal_combo.setCurrentIndex(k)
    tab.time_spin.setValue(0.5)
    tab.compute()
    wait_until(app, lambda: not tab.computing, 60)
    assert '拒絕播放' in tab.msg_lab.text()
    n = len(win.node.sent)
    tab.play()
    assert not tab.playing and len(win.node.sent) == n
    tab.time_spin.setValue(10.0)
    tab.compute()
    wait_until(app, lambda: tab.bar.value() >= 1, 20)
    tab.stop()
    wait_until(app, lambda: not tab.computing, 5)
    assert tab.result is None and tab.calc_btn.isEnabled()


# ---- 自我碰撞 ----
def test_self_collision_is_shown_and_not_played(gui, win):
    app, tab = gui[0], win.ctrl_tab
    win.set_q(EX)
    assert win.hit_lab.isHidden()
    win.solve_ik()
    assert '第 3、4、5、6 組解會撞到自己' in win.ik_msg_lab.text()
    tab.goal_combo.setCurrentIndex(2)
    tab.time_spin.setValue(3.0)
    tab.compute()
    wait_until(app, lambda: not tab.computing, 90)
    assert '撞到自己' in tab.msg_lab.text() and '拒絕播放' in tab.msg_lab.text()
    n = len(win.node.sent)
    tab.play()
    assert not tab.playing and len(win.node.sent) == n
    win.set_q([0, 90, 0, 0, 0, 0])
    assert not win.hit_lab.isHidden() and '上臂碰到機身' in win.hit_lab.text()
    win.grav_tab.pose_combo.setCurrentIndex(0)
    win.grav_tab.start()
    assert not win.grav_tab.running and '撞到自己' in win.grav_tab.msg_lab.text()
