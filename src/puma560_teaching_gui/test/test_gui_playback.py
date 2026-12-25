# -*- coding: utf-8 -*-
"""階段 7C：計算與播放的完整流程（離屏）。較慢，獨立成檔以便平行執行。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip('rclpy')
pytest.importorskip('PyQt5')
from gui_harness import make_window, wait_until  # noqa: E402
from puma560_teaching_gui.dynamics.simulate import run_case  # noqa: E402

EX = [60, -30, 30, 40, 45, -20]


def test_compute_play_stop():
    """計算（不凍結）→ 播放（發布模擬值、鎖住拉桿）→ 同步 → 重播並停止。"""
    app, win, _ = make_window()
    tab = win.ctrl_tab
    win.set_q(EX)
    win.solve_ik()
    assert [tab.goal_combo.itemText(i) for i in range(8)] == ['IK 解 %d' % (i + 1) for i in range(8)]
    start = [50, -30, 30, 40, 45, -20]
    win.set_q(start)
    tab.goal_combo.setCurrentIndex(0)
    tab.time_spin.setValue(0.5)
    tab.scale_spin.setValue(10)
    tab.payload_spin.setValue(1)
    tab.compute()
    assert not tab.play_btn.isEnabled() and tab.stop_btn.isEnabled()
    worst = wait_until(app, lambda: not tab.computing, 60)
    assert worst < 0.5                                     # 計算中視窗沒有凍結
    r = tab.result
    expect, _ = run_case(tab.cfg, 'P2', np.radians(start), np.radians(EX), 0.5, 1.1, 1.0)
    np.testing.assert_allclose(r.q, expect.q, atol=1e-9)
    np.testing.assert_allclose(tab.terms['inertia'] + tab.terms['velocity'] + tab.terms['gravity'],
                               r.tau[::10], atol=1e-9)
    shown = np.array([[float(tab.res_table.item(r_, c).text()) for c in range(6)] for r_ in range(4)])
    np.testing.assert_allclose(shown[0], r.metrics['tau_max'], atol=5.1e-3)
    np.testing.assert_allclose(shown[1], r.metrics['joint_rms'], atol=5.1e-5)

    win.node.sent.clear()
    tab.play()
    assert not any(b.isEnabled() for b in win.motion_boxes)
    wait_until(app, lambda: not tab.playing, 10)
    assert all(b.isEnabled() for b in win.motion_boxes)
    sent = np.array(win.node.sent)
    assert len(sent) > 50
    np.testing.assert_allclose(sent[-1], r.q[-1], atol=1e-12)   # 沒有四捨五入到 0.1°
    np.testing.assert_allclose(win.q_rad(), r.q[-1], atol=1e-12)
    for q in sent[:-1]:                                          # 每一筆都落在模擬軌跡上
        assert np.abs(r.q - q).max(axis=1).min() < 2e-3

    tab.play()                                                   # 重播：先回起點
    np.testing.assert_allclose(win.q_rad(), r.q[0], atol=1e-12)
    wait_until(app, lambda: tab.play_timer.isActive() and len(tab.win.node.sent) > len(sent) + 15, 10)
    tab.stop()
    assert not tab.playing and all(b.isEnabled() for b in win.motion_boxes)
    np.testing.assert_allclose(win.node.sent[-1], win.q_rad(), atol=1e-15)

    tab.time_spin.setValue(1.0)                                  # 改設定後舊結果失效
    assert tab.result is None and not tab.play_btn.isEnabled()
