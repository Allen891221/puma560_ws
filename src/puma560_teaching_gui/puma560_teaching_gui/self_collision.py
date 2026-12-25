# -*- coding: utf-8 -*-
"""自我碰撞檢查：外形直接讀 URDF 的 <collision>，和 Gazebo 使用同一份。不依賴 ROS 節點。

每個外形都是凸的（圓柱、球、mesh 的凸包），兩兩用 GJK 判斷是否重疊。
相鄰連桿（共用一個關節）不檢查，和 Gazebo 的做法相同。
手臂最遠約 0.93 m，{0} 離地 1 m，碰不到地板，所以不檢查地板。
"""
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np

LINK_NAMES = ['機身', '腰部', '上臂', '前臂', '手腕（連桿 4）', '手腕（連桿 5）', '工具法蘭']
SIDES = 32
PATH_STEP = np.radians(1.0)


def _floats(el, key):
    return np.array([float(v) for v in (el.get(key) if el is not None else '0 0 0').split()])


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _shape_points(geometry):
    """外形的頂點與外擴半徑（球 = 一個點加半徑）。"""
    g = geometry[0]
    if g.tag == 'sphere':
        return np.zeros((1, 3)), float(g.get('radius'))
    if g.tag == 'cylinder':
        t = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
        # 外切正多邊形：略大於圓柱（半徑 0.5%），不會漏判
        r, h = float(g.get('radius')) / np.cos(np.pi / SIDES), float(g.get('length')) / 2
        ring = np.c_[r * np.cos(t), r * np.sin(t)]
        return np.vstack([np.c_[ring, np.full(SIDES, z)] for z in (-h, h)]), 0.0
    if g.tag == 'mesh':
        with open(g.get('filename').replace('file://', ''), 'rb') as f:
            data = f.read()
        n = struct.unpack('<I', data[80:84])[0]
        tri = np.frombuffer(data[84:], dtype=np.dtype([('v', '<f4', (4, 3)), ('a', '<u2')]), count=n)
        return np.unique(tri['v'][:, 1:].reshape(-1, 3).astype(float), axis=0), 0.0
    raise ValueError('不支援的外形：' + g.tag)


def _closest_on_simplex(P):
    """原點到單形（1～4 個點）最近的點，以及需要保留的頂點。逐一嘗試所有子集合，點數少所以夠快。"""
    best, keep = None, None
    for mask in range(1, 1 << len(P)):
        idx = [i for i in range(len(P)) if mask >> i & 1]
        A = P[idx[0]]
        if len(idx) == 1:
            x = A
        else:
            E = np.array([P[i] - A for i in idx[1:]]).T
            G = E.T @ E
            if np.linalg.det(G) < 1e-10 * np.prod(np.diag(G)):     # 幾乎共線或共面：交給較小的子集合
                continue
            c = np.linalg.solve(G, -E.T @ A)
            if (c < 0).any() or c.sum() > 1:
                continue
            x = A + E @ c
        d = x @ x
        if best is None or d < best @ best - 1e-18:
            best, keep = x, idx
    return best, keep


def convex_distance(A, B, margin=0.0):
    """兩組頂點凸包之間的距離；重疊時為 0。距離確定大於 margin 時可提早回傳下界。"""
    v = A[0] - B[0]
    simplex = [v]
    for _ in range(40):
        n2 = v @ v
        if n2 < 1e-14:
            return 0.0
        w = A[np.argmin(A @ v)] - B[np.argmax(B @ v)]
        lower = (v @ w) / np.sqrt(n2)
        if lower > margin:
            return lower
        if n2 - v @ w < 1e-10 or any(np.array_equal(w, s) for s in simplex):
            return float(np.sqrt(n2))
        simplex.append(w)
        v, keep = _closest_on_simplex(simplex)
        if len(keep) == 4:                 # 原點在四面體內
            return 0.0
        simplex = [simplex[i] for i in keep]
    return float(np.sqrt(v @ v))


class SelfCollision:
    def __init__(self, urdf_text):
        root = ET.fromstring(urdf_text)
        self.shapes = []                                   # 每個連桿：[(頂點, 半徑, 中心, 包圍半徑), ...]
        for i in range(7):
            items = []
            for c in root.findall("link[@name='link_%d']/collision" % i):
                o = c.find('origin')
                pts, r = _shape_points(c.find('geometry'))
                pts = pts @ _rpy(*_floats(o, 'rpy')).T + _floats(o, 'xyz')
                mid = (pts.min(axis=0) + pts.max(axis=0)) / 2
                items.append((pts, r, mid, np.linalg.norm(pts - mid, axis=1).max() + r))
            if not items:
                raise ValueError('link_%d 沒有碰撞外形' % i)
            self.shapes.append(items)
        self.joints = []
        for i in range(1, 7):
            o = root.find("joint[@name='joint_%d']/origin" % i)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _rpy(*_floats(o, 'rpy')), _floats(o, 'xyz')
            self.joints.append(T)

    @classmethod
    def from_package(cls):
        import xacro
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('puma560_description'), 'urdf', 'puma560.urdf.xacro')
        return cls(xacro.process_file(path).toxml())

    def _transforms(self, q):
        out = [np.eye(4)]
        for T, a in zip(self.joints, q):
            c, s = np.cos(a), np.sin(a)
            out.append(out[-1] @ T @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
        return out

    def check(self, q):
        """回傳第一組碰撞的兩個連桿編號；沒有碰撞為 None。"""
        placed = []
        for T, items in zip(self._transforms(q), self.shapes):
            placed.append([(p @ T[:3, :3].T + T[:3, 3], r, T[:3, :3] @ m + T[:3, 3], b) for p, r, m, b in items])
        for i in range(2, 7):
            for j in range(i - 1):
                for pa, ra, ma, ba in placed[i]:
                    for pb, rb, mb, bb in placed[j]:
                        if np.linalg.norm(ma - mb) < ba + bb and convex_distance(pa, pb, ra + rb) <= ra + rb:
                            return i, j
        return None

    def describe(self, q):
        hit = self.check(q)
        if hit is None:
            return ''
        return '%s碰到%s' % (LINK_NAMES[hit[0]], LINK_NAMES[hit[1]])

    def on_path(self, Q):
        """沿路徑每隔約 1° 檢查；回傳 (第一個碰撞的索引, 說明)，沒有碰撞為 None。"""
        last = None
        for k, q in enumerate(Q):
            if last is None or k == len(Q) - 1 or np.abs(q - last).max() >= PATH_STEP:
                last = q
                text = self.describe(q)
                if text:
                    return k, text
        return None
