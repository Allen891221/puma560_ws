#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""操作已安裝的教學 GUI，並以 TF、/joint_states 檢查 Gazebo 手臂。由 run.sh 呼叫。"""
import os
import sys
import time

import numpy as np
import rclpy
from PyQt5 import QtCore, QtGui, QtWidgets
from sensor_msgs.msg import Image

from puma560_teaching_gui import gui_node
from puma560_teaching_gui.dynamics.jacobian import jacobian
from puma560_teaching_gui.dynamics.model import PumaDynamics

# 練習題 ⁰₆T（抄成 4 位小數，位置 mm），與 README 5.5 節的範例相同
T_TEXT = '''[[0.5074, 0.5487, -0.6645, 68.0192], [0.5487, -0.8003, -0.2418, 415.9926],
 [-0.6645, -0.2418, -0.7071, -217.17]]'''
checks = []


def check(name, ok, detail=''):
    checks.append((name, bool(ok), detail))
    print('通過' if ok else '未通過', name, detail, flush=True)


def main():
    out = sys.argv[1]
    rclpy.init(args=sys.argv)
    node = gui_node.TeachingNode()
    cam = {}
    node.create_subscription(Image, '/demo_cam', lambda m: cam.update(msg=m), 1)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    gui_node.MONO = gui_node.make_mono_font()
    w = gui_node.TeachingWindow(node)
    w.resize(1350, 1100)
    w.show()
    tab = w.ctrl_tab

    def spin(sec, until=None):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            app.processEvents(QtCore.QEventLoop.AllEvents, 5)
            if until is not None and until():
                return True
            time.sleep(0.001)
        return until is None

    def green():
        return w.v_cmd_status.text() == '一致' and w.v_model_status.text() == '一致'

    titles = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    check('已安裝的 GUI 有原本 2 個與新增 3 個分頁', len(titles) == 5, '、'.join(titles))
    check('啟動後驗證區 ①② 為綠色', spin(20, green))

    # ---- 原有功能 ----
    for name, q in gui_node.PRESETS:
        w.set_q(q)
        spin(1.0)
        check('既有：預設姿態「%s」到位後 ①② 為綠色' % name.split(' ')[0], spin(5, green))
    w.sliders[0].setValue(-455)
    spin(1.0)
    check('既有：拉桿 θ1 = −45.5° 到位', spin(5, green) and w.q_deg[0] == -45.5)

    # ---- 完整流程 ----
    start = [0, -30, 30, 0, 45, 0]
    w.set_q(start)
    spin(1.0)
    app.clipboard().setText(T_TEXT)
    w.paste_ik_input()
    w.solve_ik_input()
    sols = w.ik_result.solutions
    check('手動輸入練習題 ⁰₆T 解出 8 組', len(sols) == 8)
    err = np.abs(np.degrees(sols[0].q) - [60, -30, 30, 40, 45, -20]).max()
    check('第 1 組解回到練習題角度', err < 0.01, '最大差 %.4f°' % err)

    rows = []
    # (IK 解, 控制器, 時間, 模型誤差 %, 負載 kg)
    for sol, kind, T, scale, payload in [(1, 'P2', 2.0, 0, 0.0), (7, 'P1', 3.0, 20, 2.0)]:
        name = '解 %d、%s、%g 秒、模型誤差 %+d%%、負載 %g kg' % (sol, kind, T, scale, payload)
        w.set_q(start)
        spin(1.5)
        w.tabs.setCurrentWidget(tab)
        tab.goal_combo.setCurrentIndex(sol - 1)
        tab.kind_combo.setCurrentIndex(gui_index(tab, kind))
        tab.time_spin.setValue(T)
        tab.scale_spin.setValue(scale)
        tab.payload_spin.setValue(payload)
        t0 = time.monotonic()
        tab.compute()
        spin(90, lambda: not tab.computing)
        print('計算耗時 %.1f 秒' % (time.monotonic() - t0), flush=True)
        r = tab.result
        check('%s：計算完成且可播放' % name, r is not None and not tab.play_problem(), tab.msg_lab.text())
        gz_err, model_ok, stamps = [], [], set()

        def sample():
            q_js, T_js = node.lookup_synced()
            if q_js is not None:
                pos, rot = w._diff(T_js, w.robot.fk(q_js))
                stamps.add(node.synced[0] if node.synced else None)
                model_ok.append(pos < gui_node.POS_TOL_MM and rot < gui_node.ROT_TOL)
                # 手臂實際關節角到「模擬軌跡上最近一點」的距離
                gz_err.append(np.abs(r.q - np.array(q_js)).max(axis=1).min())
            return not tab.playing
        tab.play()
        finished = spin(T + 10, sample)
        spin(1.0)
        check('%s：播放完成' % name, finished, tab.msg_lab.text())
        check('%s：播放中 ② 維持綠色' % name, model_ok and all(model_ok), '比較了 %d 個不同時間點' % len(stamps))
        dev = np.degrees(max(gz_err))
        check('%s：Gazebo 手臂沿模擬軌跡移動（偏離 < 0.5°）' % name, dev < 0.5, '最大偏離 %.4f°' % dev)
        pos = 1000 * np.linalg.norm(node.lookup_06()[:3, 3] - w.robot.fk(r.q[-1])[:3, 3])
        check('%s：Gazebo 末端與模擬最後姿態的 FK 相差 < 0.1 mm' % name, pos < 0.1, '%.6f mm' % pos)
        check('%s：結束後拉桿同步、①② 為綠色' % name,
              np.abs(np.array(w.q_rad()) - r.q[-1]).max() < 1e-12 and spin(5, green))
        m = r.metrics
        rows.append((name, m['tip_rms'], m['tip_steady'], pos))
        if sol == 7:
            spin(0.5)
            shot(w, cam['msg'], os.path.join(out, 'fig7_integration.png'))

    # ---- GUI 顯示值與核心模組一致 ----
    q, dyn = w.q_rad(), PumaDynamics()

    def table(t):
        return np.array([[float(t.item(a, b).text()) for b in range(6)] for a in range(t.rowCount())])
    d = [np.abs(table(w.jac_tab.J_table) - jacobian(q)).max(),
         np.abs(table(w.dyn_tab.M_table) - dyn.M(q)).max(),
         np.abs(table(w.dyn_tab.G_table)[0] - dyn.G(q)).max()]
    check('GUI 顯示的 J、M、G 與核心模組一致（只差顯示位數）', d[0] < 5.1e-5 and d[1] < 5.1e-5 and d[2] < 5.1e-4,
          '最大差 J %.1e、M %.1e、G %.1e' % tuple(d))

    lines = ['# 階段 7 整合驗收結果', '', '由 `tools/integration_check/run.sh` 自動產生：'
             '以原本的 `teaching.launch.py` 啟動 Gazebo（無視窗），操作已安裝的 GUI。', '',
             '| 項目 | 結果 | 數值 |', '|---|---|---|']
    lines += ['| %s | %s | %s |' % (n, '通過' if ok else '**未通過**', x) for n, ok, x in checks]
    lines += ['', '## 播放的兩組軌跡', '', '| 設定 | 模擬末端運動 RMS (mm) | 模擬末端穩態誤差 (mm) | Gazebo 與模擬終點差 (mm) |',
              '|---|---|---|---|'] + ['| %s | %.4g | %.4g | %.2g |' % r for r in rows]
    lines += ['', '> Gazebo 只重現 Python 模擬算出的關節位置，不是由 Gazebo 計算力矩；此驗收檢查的是播放是否忠實。', '',
              '圖 7（`fig7_integration.png`）：左為教學 GUI 的「軌跡與控制」分頁，右為同一時刻的 Gazebo 場景相機影像。', '']
    with open(os.path.join(out, 'acceptance_stage7.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    tab.shutdown()
    w.spin_timer.stop()
    w.verify_timer.stop()
    node.destroy_node()
    rclpy.try_shutdown()
    return all(ok for _, ok, _ in checks)


def gui_index(tab, kind):
    return tab.kind_combo.findData(kind)


def shot(w, msg, path):
    """GUI 與 Gazebo 影像並排存檔。"""
    gui = w.grab().toImage()
    gz = QtGui.QImage(bytes(msg.data), msg.width, msg.height, 3 * msg.width, QtGui.QImage.Format_RGB888)
    gz = gz.scaledToWidth(1100, QtCore.Qt.SmoothTransformation)
    img = QtGui.QImage(gui.width() + 20 + gz.width(), max(gui.height(), gz.height()), QtGui.QImage.Format_RGB888)
    img.fill(QtCore.Qt.white)
    p = QtGui.QPainter(img)
    p.drawImage(0, 0, gui)
    p.drawImage(gui.width() + 20, (img.height() - gz.height()) // 2, gz)
    p.end()
    img.save(path)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
