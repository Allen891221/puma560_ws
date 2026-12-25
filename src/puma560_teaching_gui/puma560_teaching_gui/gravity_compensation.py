#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重力補償節點（階段 8）：讀 /joint_states，以相同頻率發布關節力矩。分成兩段：

  1. 放開前：控制器啟動前沒有力矩，手臂會先掉下來。所以先用計算力矩控制（有位置、速度回授）
     把它帶回起始姿態，直到靜止。這一段只是準備，不列入結果。
  2. 放開後（t = 0 起）：τ = s·G(Θ)，沒有任何位置或速度回授。

兩段用同一個力矩控制器，切換時力矩不中斷。
"""
import csv
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from puma560_teaching_gui.dynamics.model import PumaDynamics

JOINT_NAMES = ['joint_%d' % i for i in range(1, 7)]
KP, KV = 100.0, 20.0          # 只用於放開前的準備階段（自訂）
# 手腕連桿慣性約 1e-4 kg·m²，M·KP 遠小於 URDF 的關節阻尼（0.5 N·m·s/rad），所以另加剛性（N·m/rad）
K_WRIST = np.array([0.0, 0.0, 0.0, 20.0, 20.0, 20.0])
STILL_DEG, STILL_SEC = 0.01, 0.3
LIVE_TAG, LIVE_PERIOD = 'LIVE', 0.04     # live:=true 時輸出給 GUI 的資料列與週期（秒）


class GravityCompensation(Node):
    def __init__(self):
        super().__init__('gravity_compensation')
        self.scale = self.declare_parameter('scale', 1.0).value
        self.duration = self.declare_parameter('duration', 0.0).value
        self.record_file = self.declare_parameter('record_file', '').value
        self.live = self.declare_parameter('live', False).value
        self.t_live = -1.0
        initial = self.declare_parameter('initial_deg', '0 -30 30 0 45 0').value
        self.q0 = np.radians([float(v) for v in initial.split()])
        self.model = PumaDynamics(include_motor_inertia=False)   # Gazebo 模型沒有馬達慣性
        self.t_release = None
        self.still_since = self.deviation = None
        self.rows = []                                           # 放開後的 (t, q, τ)
        self.pub = self.create_publisher(Float64MultiArray, '/forward_effort_controller/commands', 1)
        self.create_subscription(JointState, '/joint_states', self._on_js, 1)

    def _on_js(self, msg):
        # /joint_states 的順序不一定是 joint_1..6，必須依名稱對應
        idx = {n: k for k, n in enumerate(msg.name)}
        if not all(n in idx for n in JOINT_NAMES):
            return
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        q = np.array([msg.position[idx[n]] for n in JOINT_NAMES])
        if self.t_release is None:
            qd = np.array([msg.velocity[idx[n]] for n in JOINT_NAMES])
            tau = self.model.inverse(q, qd, KP * (self.q0 - q) - KV * qd) \
                + K_WRIST * (self.q0 - q)
            self._check_still(t, q)
        else:
            tau = self.scale * self.model.G(q)
        self.pub.publish(Float64MultiArray(data=[float(v) for v in tau]))
        if self.t_release is None:
            return
        t -= self.t_release
        if self.duration > 0:
            self.rows.append((t, q, tau))
        if self.live and t - self.t_live >= LIVE_PERIOD - 1e-6:
            self.t_live = t
            print(LIVE_TAG, '%.4f' % t, *['%.6f' % math.degrees(v) for v in q], flush=True)

    def _check_still(self, t, q):
        """誤差持續 STILL_SEC 秒都小於 STILL_DEG，就從下一筆開始放開。"""
        self.deviation = np.degrees(q - self.q0).round(3)
        if np.abs(q - self.q0).max() > math.radians(STILL_DEG):
            self.still_since = None
        elif self.still_since is None:
            self.still_since = t
        elif t - self.still_since > STILL_SEC:
            self.t_release = t
            self.get_logger().info('手臂已靜止，放開：τ = %g·G(Θ)' % self.scale)

    def run(self):
        # 先輸出一次：第一次寫 log 較慢，避免發生在放開的瞬間而延誤命令
        self.get_logger().info('準備中：把手臂帶回起始姿態')
        end = time.monotonic() + 25
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.t_release is None and time.monotonic() > end:
                raise RuntimeError('手臂無法在起始姿態靜止，目前偏差（度）：%s' % self.deviation)
            if self.rows and self.rows[-1][0] >= self.duration:
                break
        if self.record_file:
            self.save()

    def save(self):
        with open(self.record_file, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['t'] + ['q%d_deg' % i for i in range(1, 7)] + ['tau%d' % i for i in range(1, 7)])
            for t, q, tau in self.rows:
                w.writerow(['%.4f' % t] + ['%.6f' % math.degrees(v) for v in q] + ['%.6f' % v for v in tau])


def main(args=None):
    rclpy.init(args=args)
    node = GravityCompensation()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
