# -*- coding: utf-8 -*-
"""
教學 GUI 的動力學相關分頁（只有介面；計算都在 dynamics/ 內）

每個分頁：
  - 建構時傳入主視窗 win，目前姿態一律由 win.q_rad() 取得，不另存關節角
  - refresh(q)：姿態改變時由主視窗的 update_all() 呼叫
"""
import os
import signal
import subprocess
import tempfile
import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from puma560_teaching_gui.dynamics.jacobian import (
    SINGULAR, SINGULARITY_TEXT, jacobian, near_singularities, static_torque)
from puma560_teaching_gui.dynamics.controllers import KINDS, NAMES
from puma560_teaching_gui.dynamics.model import PumaDynamics, load_config
from puma560_teaching_gui.dynamics.simulate import run_case, torque_breakdown
from puma560_teaching_gui.launch_utils import gazebo_descendants, kill_gazebo
from puma560_teaching_gui.puma560_kinematics import fit_to_limits

BLUE_BG, ORANGE_BG, GRAY_BG = '#dbe9ff', '#ffe8cc', '#eeeeee'


def _num(v, fmt='%.4f'):
    """避免顯示 -0.0000。"""
    t = fmt % v
    return t[1:] if t.startswith('-') and float(t) == 0 else t


class NumberTable(QtWidgets.QTableWidget):
    """唯讀數值表，高度固定為剛好容納全部的 row。"""

    def __init__(self, font, rows, cols, row_bg=None):
        super().__init__(len(rows), len(cols))
        f = QtGui.QFont(font)
        f.setPointSize(12)
        self.setFont(f)
        self.setHorizontalHeaderLabels(cols)
        self.setVerticalHeaderLabels(rows)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.horizontalHeader().setMinimumSectionSize(50)
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.setMinimumWidth(100)
        self.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        self.verticalHeader().setDefaultSectionSize(30)
        self.setFixedHeight(self.horizontalHeader().sizeHint().height() + 30 * len(rows) + 4)
        for r in range(len(rows)):
            for c in range(len(cols)):
                it = QtWidgets.QTableWidgetItem('')
                it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                it.setForeground(QtGui.QColor('#111111'))
                it.setBackground(QtGui.QColor(row_bg[r] if row_bg else 'white'))
                self.setItem(r, c, it)

    def set_values(self, A, fmt='%.4f'):
        for r, row in enumerate(np.atleast_2d(A)):
            for c, v in enumerate(row):
                self.item(r, c).setText(_num(v, fmt))


class _ScrollTab(QtWidgets.QScrollArea):
    """螢幕不夠高時可捲動的分頁；內容放在 self.box（QVBoxLayout）。"""

    def __init__(self, win, font):
        super().__init__()
        self.win, self.mono = win, font
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        inner = QtWidgets.QWidget()
        self.box = QtWidgets.QVBoxLayout(inner)
        self.box.setContentsMargins(6, 6, 6, 6)
        self.box.setSpacing(5)
        self.setWidget(inner)

    def note(self, text):
        lab = QtWidgets.QLabel(text)
        lab.setWordWrap(True)
        lab.setStyleSheet('color: gray;')
        self.box.addWidget(lab)
        return lab


JOINT_COLS = ['關節 %d' % i for i in range(1, 7)]


# =====================================================================
# 7A Jacobian 與靜力
# =====================================================================
class JacobianTab(_ScrollTab):
    def __init__(self, win, font):
        super().__init__(win, font)
        self.box.addWidget(QtWidgets.QLabel('⁰J　藍底 3 個 row：{6} 原點線速度；橘底 3 個 row：角速度'))
        self.J_table = NumberTable(font, ['vx', 'vy', 'vz', 'ωx', 'ωy', 'ωz'], JOINT_COLS,
                                   [BLUE_BG] * 3 + [ORANGE_BG] * 3)
        self.box.addWidget(self.J_table)

        line = QtWidgets.QHBoxLayout()
        self.det_lab = QtWidgets.QLabel()
        self.det_lab.setFont(font)
        self.state_lab = QtWidgets.QLabel()
        line.addWidget(self.det_lab)
        line.addWidget(self.state_lab)
        line.addStretch(1)
        self.box.addLayout(line)
        self.sing_lab = QtWidgets.QLabel()
        self.sing_lab.setWordWrap(True)
        self.sing_lab.setStyleSheet('color: #b00000;')
        self.box.addWidget(self.sing_lab)

        self.box.addWidget(QtWidgets.QLabel('末端受力 F'))
        grid = QtWidgets.QGridLayout()
        clear = QtWidgets.QPushButton('清除')
        clear.clicked.connect(self.clear_force)
        grid.addWidget(clear, 0, 6, 2, 1)
        self.F_spins = []
        for k, name in enumerate(['fx', 'fy', 'fz', 'nx', 'ny', 'nz']):
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(-1000.0, 1000.0)
            sp.setDecimals(2)
            sp.setMinimumWidth(90)
            sp.setSuffix(' N' if k < 3 else ' N·m')
            sp.valueChanged.connect(lambda _: self.refresh(self.win.q_rad()))
            grid.addWidget(QtWidgets.QLabel(name), k // 3, 2 * (k % 3))
            grid.addWidget(sp, k // 3, 2 * (k % 3) + 1)
            grid.setColumnStretch(2 * (k % 3) + 1, 1)
            self.F_spins.append(sp)
        self.box.addLayout(grid)
        self.tau_table = NumberTable(font, ['τ (N·m)'], JOINT_COLS)
        self.box.addWidget(self.tau_table)
        self.note('τ = ⁰Jᵀ·F。F 以 {0} 表示、作用於 {6} 原點，是手臂「施加給環境」的力與力矩（Craig 慣例）；'
                  '若要輸入環境施加給手臂的力，請變號。τ 不含手臂自重。')
        self.box.addStretch(1)

    def clear_force(self):
        for sp in self.F_spins:
            sp.blockSignals(True)
            sp.setValue(0.0)
            sp.blockSignals(False)
        self.refresh(self.win.q_rad())

    def refresh(self, q):
        robot = self.win.robot
        J = jacobian(q, robot)
        self.J_table.set_values(J)
        self.det_lab.setText('det(⁰J) = %s' % _num(np.linalg.det(J), '%.6f'))
        found = near_singularities(q, robot)
        if found:
            names = ['%s%s' % ('' if v < SINGULAR else '接近', SINGULARITY_TEXT[k][0]) for k, v in found]
            self.state_lab.setText('▲ ' + '、'.join(names))
            self.state_lab.setStyleSheet('color: #b00000; font-weight: bold;')
            self.sing_lab.setVisible(True)
            self.sing_lab.setText('\n'.join('%s：%s' % SINGULARITY_TEXT[k] for k, _ in found))
        else:
            self.state_lab.setText('● 正常')
            self.state_lab.setStyleSheet('color: #1e8e3e; font-weight: bold;')
            self.sing_lab.setVisible(False)
        self.tau_table.set_values(static_torque(q, [sp.value() for sp in self.F_spins], robot))


# =====================================================================
# 7B 動力學
# =====================================================================
class DynamicsTab(_ScrollTab):
    def __init__(self, win, font):
        super().__init__(win, font)
        self.base = PumaDynamics(win.robot)
        self.base_no_motor = PumaDynamics(win.robot, include_motor_inertia=False)
        self.payload_pos = load_config('simulation_params.yaml')['experiments']['payload_position']

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel('末端負載'))
        self.payload_spin = QtWidgets.QDoubleSpinBox()
        self.payload_spin.setRange(0.0, 5.0)
        self.payload_spin.setSingleStep(0.5)
        self.payload_spin.setSuffix(' kg')
        self.payload_spin.valueChanged.connect(lambda _: self.refresh(self.win.q_rad()))
        top.addWidget(self.payload_spin)
        self.motor_check = QtWidgets.QCheckBox('含馬達等效慣性')
        self.motor_check.setChecked(True)
        self.motor_check.toggled.connect(lambda _: self.refresh(self.win.q_rad()))
        top.addWidget(self.motor_check)
        top.addStretch(1)
        self.box.addLayout(top)

        self.M_lab = QtWidgets.QLabel()
        self.box.addWidget(self.M_lab)
        self.M_table = NumberTable(font, [str(i) for i in range(1, 7)], JOINT_COLS, [BLUE_BG] * 6)
        self.box.addWidget(self.M_table)
        self.box.addWidget(QtWidgets.QLabel('G(Θ)：靜止時支撐手臂所需的關節力矩（N·m）'))
        self.G_table = NumberTable(font, ['無負載', '有負載', '差值'], JOINT_COLS,
                                   ['white', ORANGE_BG, GRAY_BG])
        self.box.addWidget(self.G_table)
        self.note('負載視為點質量，位於 {6} 的 (%g, %g, %g) m（自訂）。馬達等效慣性只加在 M 的對角線，'
                  '不影響 G。忽略摩擦。' % tuple(self.payload_pos))
        self.box.addStretch(1)

    def refresh(self, q):
        mass = self.payload_spin.value()
        base = self.base if self.motor_check.isChecked() else self.base_no_motor
        model = base.with_payload(mass, self.payload_pos)
        self.M_lab.setText('M(Θ)（kg·m²）' + ('，含 %g kg 負載' % mass if mass else ''))
        self.M_table.set_values(model.M(q))
        G0, G1 = base.G(q), model.G(q)
        self.G_table.set_values([G0, G1, G1 - G0], '%.3f')


# =====================================================================
# 7C 軌跡與控制
# =====================================================================
MAX_JOINT_SPEED = 3.0     # rad/s，與 puma560.urdf.xacro 的 <limit velocity> 相同（有測試比對）
PLAY_PERIOD_MS = 10       # 播放時發布命令的週期（100 Hz）


class SimWorker(QtCore.QThread):
    """在背景執行緒模擬，避免視窗凍結。"""
    progressed = QtCore.pyqtSignal(int)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, kwargs, collision):
        super().__init__()
        self.kwargs, self.collision, self.cancelled = kwargs, collision, False

    def _progress(self, fraction):
        self.progressed.emit(int(100 * fraction))
        return not self.cancelled

    def run(self):
        try:
            result, model = run_case(progress=self._progress, **self.kwargs)
            if result is None:
                self.done.emit(None)
                return
            hit = self.collision.on_path(result.q) if self.collision else None
            self.done.emit((result, torque_breakdown(model, result), hit))
        except Exception as e:   # 執行緒內的例外要送回主執行緒顯示
            self.failed.emit('%s: %s' % (type(e).__name__, e))


class Plot(QtWidgets.QWidget):
    """內嵌 matplotlib 圖；沒有安裝時只顯示提示，不影響其他功能。"""

    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = self.pending = None
        try:
            import matplotlib
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
        except ImportError:
            lay.addWidget(QtWidgets.QLabel('未安裝 matplotlib，無法顯示圖。'))
            return
        matplotlib.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
        self.fig = Figure(figsize=(5.5, 2.6), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(240)
        # 滾輪留給分頁捲動
        self.canvas.wheelEvent = lambda e: e.ignore()
        lay.addWidget(self.canvas)

    def show_data(self, *args):
        """以 args 重畫。沒有顯示時先記著，切換過來再畫：畫圖約需 0.1～0.2 秒，會拖慢計算與播放。"""
        self.pending = args
        if self.isVisible():
            self._flush()

    def _flush(self):
        if self.pending is not None:
            args, self.pending = self.pending, None
            self.draw(*args)

    def showEvent(self, event):
        super().showEvent(event)
        self._flush()


class TorquePlot(Plot):
    """力矩拆解圖。"""
    LINES = [('inertia', '慣性項', '#257de0', '--'), ('velocity', '速度項', '#f47230', '-.'),
             ('gravity', '重力項', '#00b894', ':'), ('total', '總和（控制器輸出）', '#191919', '-')]

    def draw(self, terms, joint, T):
        if self.canvas is None:
            return
        self.fig.clear()
        if terms is not None:
            ax = self.fig.add_subplot()
            for key, name, color, ls in self.LINES:
                ax.plot(terms['t'], terms[key][:, joint], color=color, ls=ls, lw=1.8, label=name)
            ax.axvline(T, color='#888888', lw=0.8)
            ax.set_xlabel('時間 (s)；灰色直線為軌跡結束', fontsize=9)
            ax.set_ylabel('關節 %d 力矩 (N·m)' % (joint + 1), fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(color='#e6e6e6')
            ax.spines[['top', 'right']].set_visible(False)
            self.fig.legend(loc='outside upper center', ncol=4, fontsize=8, frameon=False)
        self.canvas.draw_idle()


class ControlTab(_ScrollTab):
    """選終點 → 計算（背景模擬）→ 播放（把模擬的實際軌跡發布給 Gazebo）。"""

    def __init__(self, win, font, presets):
        super().__init__(win, font)
        self.cfg = load_config('simulation_params.yaml')
        self.fixed_goals = [(name, np.radians(q)) for name, q in presets]
        self.fixed_goals.append(('階段 5 的軌跡終點', np.radians(self.cfg['trajectory']['end_deg'])))
        self.ik_seen = None
        self.worker = self.result = self.terms = self.hit = None
        self.result_goal = ''
        self.play_q = None
        self.clock = QtCore.QElapsedTimer()
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.play_timer.setInterval(PLAY_PERIOD_MS)
        self.play_timer.timeout.connect(self._play_step)
        self.wait_timer = QtCore.QTimer(self)      # 播放前等手臂回到起點
        self.wait_timer.setSingleShot(True)
        self.wait_timer.timeout.connect(self._start_play)

        # ---- 設定 ----
        self.inputs = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(self.inputs)
        g.setContentsMargins(0, 0, 0, 0)
        g.addWidget(QtWidgets.QLabel('起點：目前姿態'), 0, 0, 1, 2)
        g.addWidget(QtWidgets.QLabel('終點'), 0, 2)
        self.goal_combo = QtWidgets.QComboBox()
        self.goal_combo.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        g.addWidget(self.goal_combo, 0, 3)
        self.time_spin = self._spin(0.5, 10.0, self.cfg['trajectory']['duration'], 0.5, ' s')
        self.scale_spin = self._spin(-50, 50, 0, 5, ' %', 0)
        self.payload_spin = self._spin(0, 5, 0, 0.5, ' kg')
        self.kind_combo = QtWidgets.QComboBox()
        for k in KINDS:
            self.kind_combo.addItem(NAMES[k], k)
        self.kind_combo.setCurrentIndex(KINDS.index('P2'))
        for r, c, text, w in [(1, 0, '時間', self.time_spin), (1, 2, '控制器', self.kind_combo),
                              (2, 0, '負載', self.payload_spin), (2, 2, '模型誤差', self.scale_spin)]:
            g.addWidget(QtWidgets.QLabel(text), r, c)
            g.addWidget(w, r, c + 1)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 2)
        self.scale_spin.setToolTip('控制器模型的質量與連桿慣性比真實手臂多（＋）或少（−）多少；質心、馬達慣性不變')
        self.payload_spin.setToolTip('真實手臂末端的點質量，控制器不知道')
        for w in (self.time_spin, self.scale_spin, self.payload_spin):
            w.valueChanged.connect(self._invalidate)
        for w in (self.kind_combo, self.goal_combo):
            w.currentIndexChanged.connect(self._invalidate)
        self.box.addWidget(self.inputs)

        # ---- 按鈕 ----
        line = QtWidgets.QHBoxLayout()
        self.calc_btn = QtWidgets.QPushButton('計算')
        self.play_btn = QtWidgets.QPushButton('播放')
        self.stop_btn = QtWidgets.QPushButton('停止')
        self.bar = QtWidgets.QProgressBar()
        for b, f in ((self.calc_btn, self.compute), (self.play_btn, self.play), (self.stop_btn, self.stop)):
            b.clicked.connect(lambda _=False, fn=f: fn())
            line.addWidget(b)
        line.addWidget(self.bar, 1)
        self.box.addLayout(line)
        self.msg_lab = QtWidgets.QLabel()
        self.msg_lab.setWordWrap(True)
        self.box.addWidget(self.msg_lab)
        self.note('Gazebo 只重現 Python 模擬算出的關節位置，不是由 Gazebo 自己計算力矩。')

        # ---- 結果 ----
        self.sum_lab = QtWidgets.QLabel()
        self.sum_lab.setWordWrap(True)
        self.box.addWidget(self.sum_lab)
        self.res_table = NumberTable(
            font, ['最大力矩 (N·m)', '運動 RMS (°)', '穩態誤差 (°)', '最大速度 (rad/s)'], JOINT_COLS)
        self.box.addWidget(self.res_table)
        line = QtWidgets.QHBoxLayout()
        line.addWidget(QtWidgets.QLabel('力矩拆解：'))
        self.joint_combo = QtWidgets.QComboBox()
        self.joint_combo.addItems(JOINT_COLS)
        self.joint_combo.setCurrentIndex(1)
        self.joint_combo.currentIndexChanged.connect(lambda _: self._draw())
        line.addWidget(self.joint_combo)
        line.addStretch(1)
        self.box.addLayout(line)
        self.plot = TorquePlot()
        self.box.addWidget(self.plot, 1)
        self._rebuild_goals()
        self._message('設定終點後按「計算」。')
        self._update_buttons()

    @staticmethod
    def _spin(lo, hi, value, step, suffix, decimals=1):
        sp = QtWidgets.QDoubleSpinBox()
        sp.setDecimals(decimals)
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setSuffix(suffix)
        sp.setValue(value)
        return sp

    # ---- 狀態 ----
    @property
    def computing(self):
        return self.worker is not None

    @property
    def playing(self):
        return self.play_timer.isActive() or self.wait_timer.isActive()

    def _message(self, text, error=False):
        self.msg_lab.setText(text)
        self.msg_lab.setStyleSheet('color: #b00000; font-weight: bold;' if error else '')

    def _update_buttons(self):
        busy = self.computing or self.playing
        self.inputs.setEnabled(not busy)
        self.calc_btn.setEnabled(not busy)
        self.play_btn.setEnabled(not busy and self.result is not None)
        self.stop_btn.setEnabled(busy)

    def _clear_result(self):
        self.result = self.terms = None
        self.sum_lab.setText('')
        for r in range(self.res_table.rowCount()):
            for c in range(6):
                self.res_table.item(r, c).setText('')
        self.bar.setValue(0)
        self._draw()

    def _invalidate(self, *_):
        """設定改變後，舊結果不再對應目前設定，清掉以免誤播。"""
        if self.result is not None:
            self._clear_result()
            self._message('設定已更改，請重新計算。')
            self._update_buttons()

    def _limits_rad(self):
        return [(np.radians(lo), np.radians(hi)) for lo, hi in self.win.limits]

    # ---- 終點 ----
    def refresh(self, _q):
        if self.win.ik_result is not self.ik_seen:
            self._rebuild_goals()

    def _rebuild_goals(self):
        self.ik_seen = self.win.ik_result
        before = self.goal_combo.currentText(), self.goal_combo.currentData()
        self.goal_combo.blockSignals(True)
        self.goal_combo.clear()
        goals = []
        if self.ik_seen is not None:
            goals = [('IK 解 %d' % (i + 1), s.q) for i, s in enumerate(self.ik_seen.solutions)]
        for name, q in goals + self.fixed_goals:
            fitted = fit_to_limits(q, self._limits_rad())
            self.goal_combo.addItem(name + ('' if fitted is not None else '（超出關節範圍）'),
                                    None if fitted is None else [float(v) for v in fitted])
            if fitted is None:
                self.goal_combo.model().item(self.goal_combo.count() - 1).setEnabled(False)
        k = self.goal_combo.findText(before[0])
        if k < 0 or self.goal_combo.itemData(k) is None:
            k = next(i for i in range(self.goal_combo.count()) if self.goal_combo.itemData(i) is not None)
        self.goal_combo.setCurrentIndex(k)
        self.goal_combo.blockSignals(False)
        if not self.playing and before != (self.goal_combo.currentText(), self.goal_combo.currentData()):
            self._invalidate()

    # ---- 計算 ----
    def compute(self):
        goal = self.goal_combo.currentData()
        if self.computing or self.playing or goal is None:
            return
        self._clear_result()
        self.result_goal = self.goal_combo.currentText()
        self._message('計算中…')
        self.worker = SimWorker(dict(
            cfg=self.cfg, kind=self.kind_combo.currentData(), q0=np.array(self.win.q_rad()),
            qf=np.array(goal), T=self.time_spin.value(), scale=1 + self.scale_spin.value() / 100,
            payload=self.payload_spin.value()), self.win.collision)
        self.worker.progressed.connect(self.bar.setValue)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()
        self._update_buttons()

    def _finish_worker(self):
        self.worker.wait()
        self.worker = None

    def _on_failed(self, text):
        self._finish_worker()
        self._message('計算失敗：' + text, error=True)
        self._update_buttons()

    def _on_done(self, payload):
        self._finish_worker()
        if payload is None:
            self.bar.setValue(0)
            self._message('已停止計算。')
        else:
            self.result, self.terms, self.hit = payload
            self.bar.setValue(100)
            m = self.result.metrics
            for r, row in enumerate([m['tau_max'], m['joint_rms'], m['joint_steady'],
                                     np.abs(self.result.qd).max(axis=0)]):
                for c, v in enumerate(row):
                    self.res_table.item(r, c).setText(_num(v, '%.2f' if r == 0 else '%.4f'))
            self.sum_lab.setText('末端位置誤差：運動 RMS %.3f mm、最大 %.3f mm、穩態 %.3f mm'
                                 % (m['tip_rms'], m['tip_max'], m['tip_steady']))
            problem = self.play_problem()
            self._message(problem or '計算完成（終點：%s），可以播放。' % self.result_goal, error=bool(problem))
        self._draw()
        self._update_buttons()

    def _draw(self):
        self.plot.show_data(self.terms, self.joint_combo.currentIndex(),
                            self.result.T if self.result is not None else 0.0)

    # ---- 播放 ----
    def play_problem(self):
        """不能播放的原因；可以播放時回傳空字串。"""
        speed = np.abs(self.result.qd).max(axis=0)
        j = int(np.argmax(speed))
        if speed[j] > MAX_JOINT_SPEED:
            return ('關節 %d 最大速度 %.2f rad/s，超過 URDF 上限 %g rad/s，拒絕播放。請加長時間。'
                    % (j + 1, speed[j], MAX_JOINT_SPEED))
        lim = np.array(self._limits_rad())
        if (self.result.q < lim[:, 0]).any() or (self.result.q > lim[:, 1]).any():
            return '模擬的軌跡超出關節範圍，拒絕播放。'
        if self.hit:
            return ('第 %.2f 秒手臂會撞到自己（%s），拒絕播放。請換一個終點，或先移到別的起點。'
                    % (self.result.t[self.hit[0]], self.hit[1]))
        return ''

    def play(self):
        if self.result is None or self.computing or self.playing:
            return
        problem = self.play_problem()
        if problem:
            self._message(problem, error=True)
            return
        self.win.lock_motion(True)
        gap = float(np.abs(np.array(self.win.q_rad()) - self.result.q[0]).max())
        if gap > 1e-9:       # 不在起點（例如重播）：先回起點，再等手臂到位
            self._message('先回到軌跡起點…')
            self.win.set_q(np.degrees(self.result.q[0]))
            self.wait_timer.start(int(1000 * (gap / MAX_JOINT_SPEED + 0.5)))
        else:
            self._start_play()
        self._update_buttons()

    def _start_play(self):
        self.play_q = self.result.q[0]
        self._message('播放中（重現模擬得到的實際軌跡）…')
        self.clock.start()
        self.play_timer.start()
        self._play_step()
        self._update_buttons()

    def _play_step(self):
        r, t = self.result, self.clock.elapsed() / 1000.0
        self.bar.setValue(min(100, int(100 * t / r.t[-1])))
        if t >= r.t[-1]:
            self.play_q = r.q[-1]
            self._end_play('播放完成，拉桿已同步到最後姿態。')
            return
        # 直接發布模擬數值，不經過 0.1° 解析度的拉桿
        self.play_q = np.array([np.interp(t, r.t, r.q[:, j]) for j in range(6)])
        self.win.node.publish(self.play_q)

    def _end_play(self, text):
        self.play_timer.stop()
        self.wait_timer.stop()
        self.win.lock_motion(False)
        if self.play_q is not None:
            self.win.set_q(np.degrees(self.play_q))     # 發布最後姿態並同步拉桿
        self.play_q = None
        self._message(text)
        self._update_buttons()

    def stop(self):
        if self.computing:
            self.worker.cancelled = True
            self._message('停止中…')
        elif self.playing:
            self._end_play('已停止播放，拉桿已同步到停止時的姿態。')

    def shutdown(self):
        """關閉視窗前呼叫：停止播放並等背景執行緒結束。"""
        self.play_timer.stop()
        self.wait_timer.stop()
        if self.worker is not None:
            self.worker.cancelled = True
            self.worker.wait()


# =====================================================================
# 重力補償（在另一個獨立的 Gazebo 執行 dynamics.launch.py）
# =====================================================================
class DriftPlot(Plot):
    """關節 2、3 相對起始姿態的偏移；每個補償比例一條線。"""
    STYLES = [('#257de0', '-'), ('#f47230', '--'), ('#00b894', '-.'), ('#191919', ':')]

    def draw(self, runs, seconds):
        if self.canvas is None:
            return
        self.fig.clear()
        axes = self.fig.subplots(1, 2, sharey=True)
        lo, hi = -1.0, 1.0            # 至少 ±1°，避免把 0.001° 的變化放大成整張圖
        for c, ax in enumerate(axes):
            for k, run in enumerate(runs):
                color, ls = self.STYLES[k % len(self.STYLES)]
                a = np.array(run['data']).reshape(-1, 7)
                d = a[:, 2 + c] - run['q0'][1 + c]
                lo, hi = min([lo, *d]), max([hi, *d])
                ax.plot(a[:, 0], d, color=color, ls=ls, lw=1.8, label='s = %g' % run['scale'])
            ax.set_xlim(0, seconds)
            ax.set_title('關節 %d' % (c + 2), fontsize=9, loc='left')
            ax.set_xlabel('放開後時間 (s)', fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(color='#e6e6e6')
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        axes[0].set_ylabel('偏移 (°)', fontsize=9)
        if runs:
            self.fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center',
                            ncol=4, fontsize=8, frameon=False)
        self.canvas.draw_idle()


class GravityTab(_ScrollTab):
    """選姿態與補償比例 → 啟動獨立的 Gazebo → 即時畫出 θ2、θ3 的偏移。

    教學模式的 Gazebo 沒有重力、關節是位置控制，不能直接用來做這個實驗。這裡以另一組
    ROS_DOMAIN_ID 與 IGN_PARTITION 啟動 dynamics.launch.py，兩邊的 topic 不會互相干擾。
    關節角由補償節點寫到 launch 的輸出檔，再由計時器讀取。
    """
    SECONDS = 5.0             # 比較與畫圖的時間長度
    START_TIMEOUT = 60.0      # 等待手臂放開的上限（實際秒數）
    MAX_RUNS = 4
    POSES = [('計畫姿態 (0,−30,30,0,45,0)', (0, -30, 30, 0, 45, 0)),
             ('補充姿態 (0,−30,120,0,45,0)', (0, -30, 120, 0, 45, 0))]

    def __init__(self, win, font):
        super().__init__(win, font)
        self.model = PumaDynamics(win.robot)
        self.runs = []                     # {'q0', 'scale', 'data': [[t, q1..q6], ...]}
        self.proc = self.log = None
        self.stopping = self.finished = False
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)

        self.inputs = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(self.inputs)
        g.setContentsMargins(0, 0, 0, 0)
        self.pose_combo = QtWidgets.QComboBox()
        self.pose_combo.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.pose_combo.addItem('目前姿態（拉桿）', None)
        for name, q in self.POSES:
            self.pose_combo.addItem(name, q)
        self.pose_combo.currentIndexChanged.connect(lambda _: self._show_G())
        self.scale_spin = QtWidgets.QDoubleSpinBox()
        self.scale_spin.setRange(0.0, 1.2)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(1.0)
        self.scale_spin.setToolTip('τ = s·G(Θ)：0 = 不補償、1 = 完全補償')
        self.window_check = QtWidgets.QCheckBox('開啟 Gazebo 視窗')
        self.window_check.setChecked(True)
        g.addWidget(QtWidgets.QLabel('起始姿態'), 0, 0)
        g.addWidget(self.pose_combo, 0, 1, 1, 3)
        g.addWidget(QtWidgets.QLabel('補償比例 s'), 1, 0)
        g.addWidget(self.scale_spin, 1, 1)
        for c, s in enumerate((0.0, 0.8, 1.0)):
            b = QtWidgets.QPushButton('%g' % s)
            b.setMaximumWidth(50)
            b.clicked.connect(lambda _=False, v=s: self.scale_spin.setValue(v))
            g.addWidget(b, 1, 4 + c)
        g.addWidget(self.window_check, 0, 4, 1, 3)
        g.setColumnStretch(1, 1)
        self.box.addWidget(self.inputs)
        self.G_lab = QtWidgets.QLabel()

        line = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton('開始')
        self.stop_btn = QtWidgets.QPushButton('停止')
        self.clear_btn = QtWidgets.QPushButton('清除結果')
        for b, f in ((self.start_btn, self.start), (self.stop_btn, self.stop), (self.clear_btn, self.clear)):
            b.clicked.connect(lambda _=False, fn=f: fn())
            line.addWidget(b)
        line.addSpacing(10)
        line.addWidget(self.G_lab)
        line.addStretch(1)
        self.box.addLayout(line)
        self.msg_lab = QtWidgets.QLabel()
        self.msg_lab.setWordWrap(True)
        self.box.addWidget(self.msg_lab)
        self.res_lab = QtWidgets.QLabel()
        self.box.addWidget(self.res_lab)
        self.plot = DriftPlot()
        self.box.addWidget(self.plot, 1)
        self.note('會另外開一個有重力、關節為力矩控制的 Gazebo，教學用的手臂不受影響。放開前先把手臂帶回'
                  '起始姿態，放開後沒有位置回授。只驗證靜態重力項 G(Θ)，沒有驗證 M 和 V；'
                  '垂下的手臂會停在碰到機身的位置；快慢受 URDF 的阻尼與速度上限影響，不代表實機。')
        self._message('選姿態與比例後按「開始」。同一姿態的結果會疊在一起比較。')
        self._redraw()
        self._update_buttons()

    # ---- 顯示 ----
    @property
    def running(self):
        return self.proc is not None

    def _message(self, text, error=False):
        self.msg_lab.setText(text)
        self.msg_lab.setStyleSheet('color: #b00000; font-weight: bold;' if error else '')

    def _update_buttons(self):
        self.inputs.setEnabled(not self.running)
        self.start_btn.setEnabled(not self.running)
        self.clear_btn.setEnabled(not self.running and bool(self.runs))
        self.stop_btn.setEnabled(self.running and not self.stopping)

    def pose_deg(self):
        q = self.pose_combo.currentData()
        return [float(v) for v in (self.win.q_deg if q is None else q)]

    def refresh(self, _q):
        self._show_G()

    def _show_G(self):
        G = self.model.G(np.radians(self.pose_deg()))
        self.G_lab.setText('G2 = %s、G3 = %s N·m' % (_num(G[1], '%.2f'), _num(G[2], '%.2f')))

    def _redraw(self):
        self.plot.show_data(self.runs, self.SECONDS)
        lines = []
        for run in self.runs:
            if run['data']:
                d = np.abs(np.array(run['data'])[:, 1:] - run['q0']).max(axis=0)
                lines.append('s = %g：θ2 %.3f°、θ3 %.3f°' % (run['scale'], d[1], d[2]))
        if lines:
            lines.insert(0, '5 秒內最大偏移，起始姿態 (%s)°' % ', '.join('%g' % round(v, 2) for v in self.runs[0]['q0']))
        self.res_lab.setText('\n'.join(lines))

    def clear(self):
        if not self.running:
            self.runs = []
            self._redraw()
            self._update_buttons()

    # ---- 執行 ----
    def _command(self, pose, scale):
        return ['ros2', 'launch', 'puma560_gazebo', 'dynamics.launch.py', 'live:=true',
                'headless:=%s' % ('false' if self.window_check.isChecked() else 'true'),
                'scale:=%g' % scale, 'initial_deg:=' + ' '.join('%.4f' % v for v in pose)]

    def start(self):
        if self.running:
            return
        pose, scale = self.pose_deg(), round(self.scale_spin.value(), 3)
        hit = self.win.collision.describe(np.radians(pose)) if self.win.collision else ''
        if hit:
            self._message('起始姿態會撞到自己（%s），請換一個姿態。' % hit, error=True)
            return
        if self.runs and np.abs(np.array(self.runs[0]['q0']) - pose).max() > 1e-3:
            self.runs = []                 # 姿態不同，不能疊在一起比較
        self.runs = [r for r in self.runs if r['scale'] != scale][-(self.MAX_RUNS - 1):]
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', IGN_PARTITION='puma560_gravity_gui_%d' % os.getpid())
        # Linux 可用的 domain 為 0～101；和教學模式錯開即可
        env['ROS_DOMAIN_ID'] = str((int(env.get('ROS_DOMAIN_ID') or 0) + 41) % 102)
        self.log = tempfile.TemporaryFile('w+b')
        try:
            self.proc = subprocess.Popen(self._command(pose, scale), env=env, stdout=self.log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            self.log.close()
            self._message('無法啟動：%s' % e, error=True)
            return
        self.runs.append({'q0': pose, 'scale': scale, 'data': []})
        self.read_pos, self.tail, self.lines = 0, b'', []
        self.stopping = self.finished = False
        self.gazebo = []
        self.t_start = self.t_draw = time.monotonic()
        self._message('啟動 Gazebo 中（約十秒）…')
        self._redraw()
        self._update_buttons()
        self.timer.start()

    def _read_lines(self):
        """讀取輸出檔新增的完整行。子行程共用同一個檔案位置，所以用 pread，不移動它。"""
        chunk = os.pread(self.log.fileno(), 1 << 20, self.read_pos)
        self.read_pos += len(chunk)
        *lines, self.tail = (self.tail + chunk).split(b'\n')
        return [v.decode('utf-8', 'replace') for v in lines]

    def _poll(self):
        run, got = self.runs[-1], False
        for text in self._read_lines():
            words = text.split()
            if 'LIVE' in words:
                v = [float(x) for x in words[words.index('LIVE') + 1:]]
                if len(v) == 7 and v[0] <= self.SECONDS + 1e-6:
                    run['data'].append(v)
                    got = True
                elif len(v) == 7:
                    self.finished = True
            else:
                self.lines = (self.lines + [text])[-200:]
                if '準備中' in text and not self.stopping:
                    self._message('準備中：把手臂帶回起始姿態…')
        if self.stopping:
            if self.proc.poll() is not None or time.monotonic() > self.t_kill:
                self._end()
            return
        if got:
            self._message('已放開，補償比例 s = %g：%.1f / %g 秒' % (run['scale'], run['data'][-1][0], self.SECONDS))
            if time.monotonic() - self.t_draw > 0.4:      # 重畫較慢，不必每次輪詢都畫
                self.t_draw = time.monotonic()
                self._redraw()
        if self.proc.poll() is not None:
            self._end()
        elif self.finished:
            if self.t_draw:
                self.t_draw = 0.0
                self._redraw()             # 補上最後一段
            if self.window_check.isChecked():
                self._message('完成 %g 秒的記錄。Gazebo 保持開啟，看完按「停止」。' % self.SECONDS)
            else:
                self.stop()
        elif not run['data'] and time.monotonic() - self.t_start > self.START_TIMEOUT:
            self.stop()

    def stop(self):
        """先送 SIGINT 讓 launch 正常結束，2 秒後仍在執行就強制關閉（見 _poll）。"""
        if self.running and not self.stopping:
            self.stopping = True
            self.t_kill = time.monotonic() + 2.0
            self.gazebo = gazebo_descendants(self.proc.pid)
            self._signal(signal.SIGINT)
            self._message('關閉 Gazebo 中…')
            self._update_buttons()

    def _signal(self, sig):
        try:
            os.killpg(self.proc.pid, sig)      # 只影響本分頁啟動的 process group
        except ProcessLookupError:
            pass

    def _end(self):
        self.timer.stop()
        # Gazebo 有時不理會 SIGINT；它的 server、gui 又在別的 process group，所以逐一確認
        kill_gazebo(self.gazebo)
        self._signal(signal.SIGKILL)
        self.proc.wait()
        self.proc = None
        self.log.close()
        run = self.runs[-1]
        if run['data'] and self.finished:
            self._message('完成。可以改變比例再做一次，和目前結果比較。')
        elif self.stopping and time.monotonic() - self.t_start < self.START_TIMEOUT:
            self._message('已停止。' + ('結果只包含停止前的資料。' if run['data'] else ''))
        else:
            errors = [t for t in self.lines if 'Error' in t or 'not found' in t or '[ERROR]' in t]
            self._message('實驗沒有完成：' + (errors[-1] if errors else 'Gazebo 已關閉或啟動逾時。'), error=True)
        if not run['data']:
            self.runs.pop()
        self._redraw()
        self._update_buttons()

    def shutdown(self):
        """關閉視窗前呼叫：結束本分頁啟動的 Gazebo。"""
        if self.running:
            self.gazebo = gazebo_descendants(self.proc.pid)
            self._signal(signal.SIGINT)
            try:
                self.proc.wait(2.0)
            except subprocess.TimeoutExpired:
                pass
            self._end()
