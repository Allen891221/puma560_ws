# -*- coding: utf-8 -*-
"""階段 8：動力學模式的 URDF。只依 URDF 規則計算位能，與 Python 的 G(Θ) 比較；不需要 Gazebo。"""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'puma560_teaching_gui'))
from test_urdf_matches_dh import XACRO, axis_angle, homog, rpy_matrix  # noqa: E402
from puma560_teaching_gui.dynamics.model import GRAVITY, PumaDynamics  # noqa: E402

POSES = [[0, 0, 0, 0, 0, 0], [0, -30, 30, 0, 45, 0], [60, -30, 30, 40, 45, -20]]


def floats(el, key, default='0 0 0'):
    return np.array([float(v) for v in el.get(key, default).split()])


def expand(*args):
    try:
        return ET.fromstring(subprocess.check_output(['xacro', XACRO, *args], text=True))
    except FileNotFoundError:
        pytest.skip('找不到 xacro 指令，請先 source /opt/ros/humble/setup.bash')


@pytest.fixture(scope='module')
def urdf():
    return expand('dynamics:=true', 'use_gazebo:=true', 'initial_deg:=0 -30 30 0 45 0')


def link_data(root):
    out = {}
    for i in range(1, 7):
        n = root.find("link[@name='link_%d']/inertial" % i)
        o, I = n.find('origin'), n.find('inertia')
        assert not floats(o, 'rpy').any()
        out[i] = (float(n.find('mass').get('value')), floats(o, 'xyz'),
                  [float(I.get(k)) for k in ('ixx', 'iyy', 'izz')])
    return out


def potential(root, links, q):
    U, T = 0.0, np.eye(4)
    for i in range(1, 7):
        j = root.find("joint[@name='joint_%d']" % i)
        o = j.find('origin')
        T = T @ homog(rpy_matrix(*floats(o, 'rpy')), floats(o, 'xyz')) @ homog(
            axis_angle(floats(j.find('axis'), 'xyz'), q[i - 1]))
        m, c, _ = links[i]
        U += m * GRAVITY * (T[2, :3] @ c + T[2, 3])
    return U


def test_urdf_gravity_matches_python(urdf):
    links, model, h, worst = link_data(urdf), PumaDynamics(), 1e-5, 0.0
    rng = np.random.default_rng(8)
    for q in list(np.radians(POSES)) + list(rng.uniform(-np.pi, np.pi, (50, 6))):
        G = [(potential(urdf, links, q + h * e) - potential(urdf, links, q - h * e)) / (2 * h)
             for e in np.eye(6)]
        worst = max(worst, np.abs(G - model.G(q)).max())
    print('URDF 位能差分與 Python G(Θ) 最大差 %.2e N·m' % worst)
    assert worst < 1e-5


def test_inertia_values_and_documented_changes(urdf):
    """除了標明的 link 1 暫定值與 link 3 的 Izz，其餘都等於論文參數；且全部符合剛體條件。"""
    model = PumaDynamics()
    for i, (m, c, I) in link_data(urdf).items():
        paper = np.diag(model.Ic[i - 1]).copy()
        assert m > 0 and max(I) <= sum(I) - max(I) + 1e-12
        if i == 1:
            assert I[2] == paper[2]
            continue
        assert m == model.m[i - 1] and (c == model.Pc[i - 1]).all()
        if i == 3:
            assert paper[2] == 0.086                       # 參數檔保留論文原值
            paper[2] = 0.0785
        np.testing.assert_allclose(I, paper, atol=1e-15)


def test_command_interface_and_default_mode(urdf):
    def interfaces(root):
        return [n.get('name') for n in root.findall('ros2_control/joint/command_interface')]
    assert interfaces(urdf) == ['effort'] * 6
    init = [float(n.text) for n in urdf.findall("ros2_control/joint/state_interface/param[@name='initial_value']")]
    np.testing.assert_allclose(np.degrees(init), POSES[1], atol=1e-12)
    teaching = expand('use_gazebo:=true')                  # 預設仍是教學模式
    assert interfaces(teaching) == ['position'] * 6
    assert [d[0] for d in link_data(teaching).values()] == [5.0, 4.0, 2.0, 0.5, 0.3, 0.2]
    assert all(not d[1].any() for d in link_data(teaching).values())


def test_collision_shapes_equal_visuals():
    """每個連桿都有碰撞外形，且和外觀相同（座標軸指示除外）；Gazebo 模型開啟自我碰撞。"""
    root = expand('use_gazebo:=true', 'show_axes:=false')
    for i in range(7):
        link = root.find("link[@name='link_%d']" % i)
        shapes = [[(ET.tostring(n.find('geometry')).split(), n.find('origin').attrib)
                   for n in link.findall(kind)] for kind in ('visual', 'collision')]
        assert shapes[0] and shapes[0] == shapes[1]
    assert root.find('gazebo/self_collide').text == 'true'
