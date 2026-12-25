# -*- coding: utf-8 -*-
"""重力補償分頁（離屏執行）：以假的 launch 指令取代 Gazebo，檢查資料讀取、比較與程序清理。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
pytest.importorskip('rclpy')
pytest.importorskip('PyQt5')
from gui_harness import make_window, wait_until  # noqa: E402
from puma560_teaching_gui.dynamics.model import PumaDynamics  # noqa: E402

# 模仿 launch 的輸出（行首有節點名稱），θ2 每秒偏移 (1 − s)·10°；另開一個不理會 SIGINT 的子行程
FAKE = '''
import os, signal, subprocess, sys, time
pose, s, end = eval(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
child = subprocess.Popen([sys.executable, '-c',
    'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)'])
print('CHILD', child.pid, 'DOMAIN', os.environ['ROS_DOMAIN_ID'], os.environ['IGN_PARTITION'], flush=True)
print('[gravity_compensation-7] 準備中', flush=True)
t = 0.0
while t <= end:
    q = list(pose); q[1] += (1 - s) * 10 * t
    sys.stdout.write('[gravity_compensation-7] LIVE %.4f ' % t); sys.stdout.flush()   # 一行分兩次寫
    print(*['%.6f' % v for v in q], flush=True)
    t += 0.05; time.sleep(0.002)
time.sleep(60)
'''


@pytest.fixture(scope='module')
def gui():
    app, w, node = make_window()
    yield app, w, node
    w.hide()
    w.verify_timer.stop()
    app.processEvents()      # 畫完排隊中的圖，不要留給下一個測試檔（會影響它的停頓量測）


@pytest.fixture
def tab(gui, monkeypatch):
    _, w, _ = gui
    w.reset()
    t = w.grav_tab
    t.end = 6.0
    monkeypatch.setattr(t, '_command', lambda pose, s: [
        sys.executable, '-c', FAKE, repr(pose), str(s), str(t.end)])
    t.window_check.setChecked(False)
    w.show()
    w.tabs.setCurrentWidget(t)
    yield t
    t.shutdown()
    t.clear()
    t.pose_combo.setCurrentIndex(0)
    w.hide()


def alive(pid):
    try:
        with open('/proc/%d/stat' % pid) as f:
            return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def child_info(tab):
    return next(v.split() for v in tab.lines if v.startswith('CHILD'))


def test_command_uses_selected_pose_and_scale(gui):
    _, w, _ = gui
    w.set_q([60, -30, 30, 40, 45, -20])
    t = w.grav_tab
    t.pose_combo.setCurrentIndex(0)
    G = PumaDynamics().G(np.radians(w.q_deg))
    assert '%.2f' % G[1] in t.G_lab.text() and '%.2f' % G[2] in t.G_lab.text()
    t.window_check.setChecked(True)
    cmd = t._command(t.pose_deg(), 0.8)
    assert 'headless:=false' in cmd and 'scale:=0.8' in cmd and 'live:=true' in cmd
    assert 'initial_deg:=60.0000 -30.0000 30.0000 40.0000 45.0000 -20.0000' in cmd


def test_all_tab_labels_fit(gui):
    app, w, _ = gui
    w.resize(1350, 860)
    w.show()
    app.processEvents()
    bar = w.tabs.tabBar()
    used = sum(bar.tabRect(i).width() for i in range(bar.count()))
    w.hide()
    assert bar.count() == 6 and used <= w.tabs.width()


def test_hidden_tab_does_not_draw(gui, monkeypatch):
    app, w, _ = gui
    t, calls = w.grav_tab, []
    monkeypatch.setattr(t.plot, 'draw', lambda *a: calls.append(a))
    w.show()
    w.tabs.setCurrentIndex(0)
    t._redraw()
    app.processEvents()
    assert not calls
    w.tabs.setCurrentWidget(t)                        # 切換過來時補畫
    assert len(calls) == 1
    w.hide()


def test_runs_are_compared_and_processes_cleaned(gui, tab):
    app, w, node = gui
    tab.pose_combo.setCurrentIndex(1)
    node.sent.clear()
    pids = []
    for s in (0.8, 1.0, 0.8):                         # 重做同一比例會取代舊結果
        tab.scale_spin.setValue(s)
        tab.start()
        assert tab.running and not tab.start_btn.isEnabled()
        worst = wait_until(app, lambda: not tab.running, 15)
        assert worst < 0.5                            # 執行時視窗不可凍結
        info = child_info(tab)
        pids.append(int(info[1]))
        assert info[3] != os.environ.get('ROS_DOMAIN_ID', '0') and 'gravity_gui' in info[4]
    assert not any(alive(p) for p in pids)            # 不理會 SIGINT 的子行程也要關掉
    assert [r['scale'] for r in tab.runs] == [1.0, 0.8]
    for r in tab.runs:
        a = np.array(r['data'])
        assert a[-1, 0] == pytest.approx(5.0)
        if tab.plot.canvas is not None:               # 曲線不可超出縱軸範圍
            lo, hi = tab.plot.fig.axes[1].get_ylim()
            assert lo < 0 and hi > (1 - r['scale']) * 50
        np.testing.assert_allclose(a[:, 2] + 30, (1 - r['scale']) * 10 * a[:, 0], atol=1e-5)
    assert 's = 0.8：θ2 10.000°' in tab.res_lab.text()
    assert '完成' in tab.msg_lab.text() and tab.start_btn.isEnabled()
    assert not node.sent                              # 不影響教學模式的手臂
    tab.pose_combo.setCurrentIndex(2)                 # 換姿態後不再和舊結果比較
    tab.start()
    assert len(tab.runs) == 1


def test_stop_shutdown_and_failure(gui, tab, monkeypatch):
    app = gui[0]
    tab.end = 1.0
    tab.start()
    wait_until(app, lambda: tab.runs[-1]['data'], 10)
    pid = int(child_info(tab)[1])
    tab.stop()
    wait_until(app, lambda: not tab.running, 5)
    assert not alive(pid) and '已停止' in tab.msg_lab.text()
    tab.start()
    wait_until(app, lambda: any(v.startswith('CHILD') for v in tab.lines), 10)
    pid = int(child_info(tab)[1])
    tab.shutdown()                                    # 關閉 GUI 時不可留下 Gazebo
    assert not tab.running and not alive(pid)
    monkeypatch.setattr(tab, '_command', lambda pose, s: ['bash', '-c', "echo \"Package 'x' not found\"; exit 1"])
    tab.start()
    wait_until(app, lambda: not tab.running, 5)
    assert '實驗沒有完成' in tab.msg_lab.text() and 'not found' in tab.msg_lab.text()
