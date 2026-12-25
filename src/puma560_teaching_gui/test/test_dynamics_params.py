# -*- coding: utf-8 -*-
"""階段 3：檢查 dynamics_params.yaml 的座標系轉換。

同一支手臂有兩份互相獨立的座標系寫法：
  本專案 yaml  ：由 Armstrong 1986 的修正式 DH 座標系轉到本專案 {i}
  下方 STD_*   ：標準 DH 的來源（RTB-P），數值照抄
兩者算出的質心世界座標與慣性若一致，代表座標轉換沒有弄錯正負號或軸向。
（這只檢查「轉換」，不能證明數值與論文原文相同。）

RTB-P 有一處與論文 Table 5 不同：link 4 質心的正負號相反（論文為 −0.019）。
本專案以論文為準，測試中只對這一項變號。
"""
import math
import os
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from puma560_teaching_gui.puma560_kinematics import Puma560, load_dh_params, rot_x, rot_z, trans  # noqa: E402

YAML = os.path.join(HERE, '..', '..', 'puma560_description', 'config', 'dynamics_params.yaml')

# RTB-P（標準 DH），link 2～6
STD_M = {2: 17.4, 3: 4.8, 4: 0.82, 5: 0.34, 6: 0.09}
STD_R = {2: [-0.3638, 0.006, 0.2275], 3: [-0.0203, -0.0141, 0.070],
         4: [0, 0.019, 0], 5: [0, 0, 0], 6: [0, 0, 0.032]}
STD_I = {2: [0.13, 0.524, 0.539], 3: [0.066, 0.086, 0.0125], 4: [1.8e-3, 1.3e-3, 1.8e-3],
         5: [0.3e-3, 0.4e-3, 0.3e-3], 6: [0.15e-3, 0.15e-3, 0.04e-3]}


@pytest.fixture(scope='module')
def links():
    with open(YAML, encoding='utf-8') as f:
        return {d['i']: d for d in yaml.safe_load(f)['links']}


def standard_frames(robot, q):
    """標準 DH：RotZ(θ)·TransZ(d)·TransX(a)·RotX(α)。尺寸用本專案的值。

    RTB-P 的第 1 軸扭角為 +90°，與本專案差在 θ1、θ2 各加 180°，其餘角度相同。
    """
    h = math.pi / 2
    rows = [(0, 0, h), (0, robot.a2, 0), (robot.d3, robot.a3, -h), (robot.d4, 0, h),
            (0, 0, -h), (0, 0, 0)]
    qs = np.array(q) + [math.pi, math.pi, 0, 0, 0, 0]
    T, out = np.eye(4), {}
    for i, (d, a, al) in enumerate(rows):
        T = T @ rot_z(qs[i]) @ trans(a, 0, d) @ rot_x(al)
        out[i + 1] = T
    return out


def test_frames_agree_with_standard_dh_source(links):
    robot = Puma560(load_dh_params())
    for q in np.random.default_rng(701).uniform(-np.pi, np.pi, (100, 6)):
        std = standard_frames(robot, q)
        np.testing.assert_allclose(std[6], robot.fk(q), atol=1e-12)   # 角度對應正確
        for i in range(2, 7):
            T = robot.chain(q, 0, i)
            assert links[i]['m'] == STD_M[i]
            r_std = np.array(STD_R[i], dtype=float)
            if i == 4:
                # RTB-P 的正負號與論文 Table 5 相反，以論文為準
                r_std = -r_std
            # 兩份來源的位數不同（0.014 / 0.0141、0.0203 / 0.02032），容許 0.15 mm
            np.testing.assert_allclose(T[:3, :3] @ links[i]['Pc'] + T[:3, 3],
                                       std[i][:3, :3] @ r_std + std[i][:3, 3], atol=1.5e-4)
            I_std = np.diag(STD_I[i])
            np.testing.assert_allclose(T[:3, :3] @ np.diag(links[i]['I_diag']) @ T[:3, :3].T,
                                       std[i][:3, :3] @ I_std @ std[i][:3, :3].T, atol=1e-12)


def test_link3_com_is_toward_wrist(links):
    """link 3 的質心應在肘到腕之間；直接照抄來源的 y = −0.070 會跑到另一側。"""
    robot = Puma560(load_dh_params())
    wrist_in_3 = robot.link_transform(4, 0.0)[:3, 3]
    assert np.dot(links[3]['Pc'], wrist_in_3) > 0


def test_inertia_is_physical(links):
    """主慣性矩必須為正，且任兩個之和不小於第三個（在量測誤差內）。

    link 3 的原始值 0.066 + 0.0125 = 0.0785 < 0.086，略違反不等式。論文說明 link 3
    單獨的值是「含手腕的量測值」減去手腕而得，所以誤差取自 Table 6 的
    Link 3 With Wrist：0.192±4%、0.0154±5%、0.212±4%，以 RMS 合成。
    """
    tol3 = np.sqrt((0.192 * 0.04) ** 2 + (0.0154 * 0.05) ** 2 + (0.212 * 0.04) ** 2)
    for i in range(2, 7):
        a, b, c = sorted(links[i]['I_diag'])
        assert a > 0
        assert a + b >= c - (tol3 if i == 3 else 0.0)
