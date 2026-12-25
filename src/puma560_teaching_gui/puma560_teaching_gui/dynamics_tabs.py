# -*- coding: utf-8 -*-
"""
教學 GUI 的動力學相關分頁（只有介面；計算都在 dynamics/ 內）

每個分頁：
  - 建構時傳入主視窗 win，目前姿態一律由 win.q_rad() 取得，不另存關節角
  - refresh(q)：姿態改變時由主視窗的 update_all() 呼叫
"""
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from puma560_teaching_gui.dynamics.jacobian import (
    SINGULAR, SINGULARITY_TEXT, jacobian, near_singularities, static_torque)
from puma560_teaching_gui.dynamics.model import PumaDynamics, load_config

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
        f.setPointSize(10)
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
        self.verticalHeader().setDefaultSectionSize(24)
        self.setFixedHeight(self.horizontalHeader().sizeHint().height() + 24 * len(rows) + 4)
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
