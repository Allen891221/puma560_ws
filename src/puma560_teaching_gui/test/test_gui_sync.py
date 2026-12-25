# -*- coding: utf-8 -*-
"""驗證區 ②：TF 落後於 /joint_states 時，仍要用同一時間戳比較，不可退回用內插值。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
pytest.importorskip('PyQt5')
rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from puma560_teaching_gui.gui_node import JOINT_NAMES, TeachingNode  # noqa: E402


@pytest.mark.parametrize('lag', [0.0, 0.5, 1.5])
def test_synced_lookup_survives_tf_lag(lag):
    rclpy.init()
    node = TeachingNode()
    try:
        for k in range(601):                                 # 3 秒，每 5 ms 一筆 /joint_states
            t = Time(nanoseconds=10 ** 9 + k * 5 * 10 ** 6).to_msg()
            js = JointState(name=JOINT_NAMES, position=[0.005 * k] * 6)
            js.header.stamp = t
            node._on_js(js)
            if k % 10 == 0 and 0.005 * k <= 3.0 - lag:       # 每 50 ms 一筆 TF，且落後 lag 秒
                tf = TransformStamped()
                tf.header.stamp, tf.header.frame_id, tf.child_frame_id = t, 'link_0', 'link_6'
                tf.transform.translation.x = 0.005 * k
                tf.transform.rotation.w = 1.0
                node.tf_buffer.set_transform(tf, 'test')
        q, T = node.lookup_synced()
        assert q[0] == T[0, 3] == pytest.approx(3.0 - lag)
        assert node.synced[0] == 10 ** 9 + round((3.0 - lag) * 1e9)
        assert np.allclose(T[:3, :3], np.eye(3))
    finally:
        node.destroy_node()
        rclpy.shutdown()
