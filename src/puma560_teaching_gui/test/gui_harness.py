# -*- coding: utf-8 -*-
"""GUI 測試用：離屏建立教學視窗，以假節點取代 ROS（只記錄發布的命令）。"""
import os
import time
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


class FakeNode:
    def __init__(self, limits='default'):
        self.limits, self.sent = limits, []

    def get_parameter(self, _name):
        return SimpleNamespace(value=self.limits)

    def get_logger(self):
        return SimpleNamespace(warn=print)

    def publish(self, q):
        self.sent.append(list(q))

    def is_stuck(self, _q):
        return False

    def lookup_06(self, stamp=None):
        raise RuntimeError('測試中沒有 TF')

    def lookup_synced(self):
        return None, None


def make_window(limits='default'):
    from PyQt5 import QtWidgets
    from puma560_teaching_gui import gui_node
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(['test'])
    app.setStyle('Fusion')
    gui_node.MONO = gui_node.make_mono_font()
    node = FakeNode(limits)
    w = gui_node.TeachingWindow(node)
    w.spin_timer.stop()       # 沒有真的 ROS 節點可以 spin
    app.processEvents()      # 先處理完視窗啟動的事件，之後量到的停頓才是操作造成的
    return app, w, node


def wait_until(app, cond, timeout):
    """跑 Qt 事件迴圈直到 cond() 成立，回傳期間事件迴圈最長的停頓（秒）。"""
    t0 = last = time.monotonic()
    worst = 0.0
    while not cond():
        app.processEvents()
        now = time.monotonic()
        worst, last = max(worst, now - last), now
        assert now - t0 < timeout, '逾時'
        time.sleep(0.002)
    return worst
