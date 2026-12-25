#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""階段 8：Gazebo 重力補償驗證。4 個姿態 × 3 種補償比例，每次放開後記錄 5 秒。

    source install/setup.bash
    python3 tools/gravity_check/run.py          # 約 1 分鐘，不開視窗

輸出（results/）：fig8_gravity_compensation.png/.md/.csv、fig8_gazebo.png、acceptance_stage8.md
每組實驗使用獨立的 ROS_DOMAIN_ID 與 IGN_PARTITION，一次平行 4 組。
"""
import os
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(WS, 'src', 'puma560_teaching_gui', 'scripts'))
from common import AQUA, BLUE, ORANGE, RESULTS, WIDTH, np, plt, save_csv, save_figure  # noqa: E402
from puma560_teaching_gui.dynamics.model import PumaDynamics  # noqa: E402

DURATION, LIMIT_DEG = 5.0, 1.0
SCALES = [0.0, 0.8, 1.0]
STYLE = {0.0: (BLUE, '-'), 0.8: (ORANGE, '--'), 1.0: (AQUA, '-.')}
# 前 3 個由計畫指定；它們的 G3 都只有約 0.2 N·m，分不出關節 3 的補償比例，所以補第 4 個
POSES = [(0, 0, 0, 0, 0, 0), (0, -30, 30, 0, 45, 0), (60, -30, 30, 40, 45, -20), (0, -30, 120, 0, 45, 0)]
PHOTO_POSE = 1            # 這個姿態另外用場景相機拍照
PARALLEL = 4


class Run:
    def __init__(self, k, pose, scale, tmp, world):
        self.pose, self.scale = pose, scale
        self.csv = os.path.join(tmp, 'run%d.csv' % k)
        self.cam = os.path.join(tmp, 'cam%d' % k) if POSES.index(pose) == PHOTO_POSE else None
        self.log = open(os.path.join(tmp, 'run%d.log' % k), 'w')
        self.env = dict(os.environ, ROS_DOMAIN_ID=str(60 + k), OPENBLAS_NUM_THREADS='1',
                        IGN_PARTITION='puma560_gravity_%d_%d' % (os.getpid(), k))
        self.procs = []
        cmd = ['ros2', 'launch', 'puma560_gazebo', 'dynamics.launch.py', 'headless:=true',
               'scale:=%g' % scale, 'duration:=%g' % DURATION, 'record_file:=' + self.csv,
               'initial_deg:=' + ' '.join('%g' % v for v in pose)]
        if self.cam:
            cmd.append('world:=' + world)
        self.start(cmd)
        if self.cam:
            self.start(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                        '/demo_cam@sensor_msgs/msg/Image[ignition.msgs.Image'])
            self.start([sys.executable, os.path.join(WS, 'tools', 'record_demo', 'cam_recorder.py'), self.cam])

    def start(self, cmd):
        self.procs.append(subprocess.Popen(cmd, env=self.env, stdout=self.log, stderr=subprocess.STDOUT,
                                           start_new_session=True))

    def finished(self):
        # 節點寫完 CSV 後結束，launch 隨之關閉；以節點的最後一筆資料判斷完成
        return self.procs[0].poll() is not None or (
            os.path.exists(self.csv) and time.time() - os.path.getmtime(self.csv) > 0.5)

    def stop(self):       # 只關閉自己啟動的 process group
        for p in self.procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        self.log.close()

    def load(self):
        if not os.path.exists(self.csv):
            raise RuntimeError('實驗沒有產生資料，記錄檔：' + self.log.name)
        a = np.genfromtxt(self.csv, delimiter=',', skip_header=1)
        assert a[-1, 0] >= DURATION
        return a


def run_all(tmp):
    from ament_index_python.packages import get_package_share_directory
    world = os.path.join(tmp, 'camera.sdf')
    subprocess.check_call([sys.executable, os.path.join(WS, 'tools', 'record_demo', 'make_demo_world.py'),
                           os.path.join(get_package_share_directory('puma560_gazebo'), 'worlds', 'dynamics.sdf'),
                           world])
    jobs = [(k, p, s) for k, (p, s) in enumerate((p, s) for p in POSES for s in SCALES)]
    runs = []
    for i in range(0, len(jobs), PARALLEL):
        batch = []
        try:
            for k, p, s in jobs[i:i + PARALLEL]:
                batch.append(Run(k, p, s, tmp, world))
            end = time.time() + 60
            while not all(r.finished() for r in batch) and time.time() < end:
                time.sleep(0.2)
        finally:
            for r in batch:
                r.stop()
        runs += batch
    return {(r.pose, r.scale): (r.load(), r.cam) for r in runs}


def pose_name(p):
    return '(' + ', '.join('%g' % v for v in p).replace('-', '−') + ')°'


def main():
    tmp = tempfile.mkdtemp(prefix='puma560_gravity.')
    data = run_all(tmp)
    model = PumaDynamics()
    checks, rows, facts, table = [], [], [], []

    def drift(pose, s):
        a = data[pose, s][0]
        return a[:, 0], a[:, 1:7] - np.array(pose)        # 相對於起始姿態的偏移（度）

    for n, pose in enumerate(POSES):
        G = model.G(np.radians(pose))
        peak = {}
        for s in SCALES:
            t, d = drift(pose, s)
            peak[s] = np.abs(d[t <= DURATION]).max(axis=0)
            table.append('| %s | %.2f | %.2f | %g | %.4g | %.4g | %.4g |' % (
                pose_name(pose), G[1], G[2], s, peak[s][1], peak[s][2], max(peak[s][[0, 3, 4, 5]])))
            for k in np.unique(np.searchsorted(t, np.arange(0, DURATION + 1e-9, 0.05))):
                rows.append([pose_name(pose), s, float(t[k])] + [float(v) for v in d[k]])
        checks.append(('姿態 %d：s = 1 時 θ2、θ3 在 5 秒內偏移 < 1°' % (n + 1),
                       max(peak[1.0][1:3]) < LIMIT_DEG, 'θ2 %.4f°、θ3 %.4f°' % tuple(peak[1.0][1:3])))
        checks.append(('姿態 %d：s = 1 的偏移小於 s = 0.8 的 1/10' % (n + 1),
                       (peak[1.0][1:3] < 0.1 * peak[0.8][1:3]).all(), 's = 0.8 為 θ2 %.1f°、θ3 %.1f°' % tuple(peak[0.8][1:3])))
        first = {s: drift(pose, s) for s in (0.0, 0.8)}
        sign = [d[np.argmax(np.abs(d[:, 1]) > 0.5), 1] for t, d in first.values()]
        checks.append(('姿態 %d：s = 0、0.8 時 θ2 先往重力方向移動' % (n + 1),
                       all(v * G[1] < 0 for v in sign), 'G2 = %.1f N·m，θ2 先%s' % (G[1], '增加' if sign[0] > 0 else '減少')))
        facts.append('姿態 %d %s：5 秒內 θ2、θ3 最大偏移，' % (n + 1, pose_name(pose)) + '；'.join(
            's = %g 為 %.3g°、%.3g°' % (s, *peak[s][1:3]) for s in SCALES))
    save_csv('fig8_gravity_compensation.csv', ['起始姿態', '補償比例 s', '放開後時間 (s)']
             + ['Δθ%d (°)' % i for i in range(1, 7)], rows)

    fig, axes = plt.subplots(len(POSES), 2, figsize=(WIDTH, 8.4), sharex=True, sharey='row')
    for r, pose in enumerate(POSES):
        G = model.G(np.radians(pose))
        for c in range(2):
            ax = axes[r, c]
            for s in SCALES:
                t, d = drift(pose, s)
                ax.plot(t, d[:, 1 + c], color=STYLE[s][0], ls=STYLE[s][1], label='s = %g' % s)
            ax.set_title('姿態 %d，關節 %d（G%d = %.1f N·m）' % (r + 1, c + 2, c + 2, G[1 + c]), loc='left')
            if c == 0:
                ax.set_ylabel('偏移 Δθ (°)')
            if r == len(POSES) - 1:
                ax.set_xlabel('放開後時間 (s)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=3)
    settings = ['姿態 %d：%s' % (i + 1, pose_name(p)) for i, p in enumerate(POSES)] + [
        '前 3 個姿態由計畫指定；它們的 G3 只有約 −0.2 N·m，單看關節 3 分不出補償比例，所以補做姿態 4',
        'τ = s·G(Θ)，G(Θ) 由 Python 依目前關節角計算，以 200 Hz 發布；放開後沒有位置或速度回授',
        '放開前，節點以計算力矩控制把手臂帶回起始姿態並靜止 0.3 秒，這一段不列入圖中',
        'link 3 的 Izz 用 0.0785 kg·m²，為 Gazebo 專用修正值、非文獻值（論文為 0.086，Gazebo 會拒收）；'
        'G(Θ) 不受影響，但會略微影響下垂的快慢',
        'link 1 的質量、質心、Ixx、Iyy 論文未提供，Gazebo 使用暫定值、非文獻值；不影響各軸的 G(Θ)',
        'Gazebo 模型不含馬達等效慣性，所以下垂的快慢不能和階段 6 的模擬直接比較',
        '只驗證靜態重力項 G(Θ)，沒有驗證 M 和 V',
        'URDF 有 damping = 0.5，會讓下垂變慢，但不影響靜止時的力矩平衡',
        'URDF 的關節速度上限為 3.0 rad/s（約 172°/s）；s = 0 時關節 2、3 有碰到上限，所以下垂段接近直線',
        '連桿不能互相穿過：s = 0、0.8 時手臂會停在碰到機身的位置，所以偏移量由示意外形決定，只表示支撐不足，不代表實機的運動',
        'Gazebo 場景照片見 `fig8_gazebo.png`（姿態 %d，放開後約 5 秒，由左至右 s = 0、0.8、1）' % (PHOTO_POSE + 1)]
    save_figure(fig, 'fig8_gravity_compensation', '圖 8：Gazebo 中三種重力補償比例的關節偏移', settings, facts,
                command='source install/setup.bash\npython3 tools/gravity_check/run.py')
    photos(data)

    lines = ['# 階段 8 驗收結果', '', '由 `tools/gravity_check/run.py` 自動產生。', '',
             '| 項目 | 結果 | 數值 |', '|---|---|---|'] + \
            ['| %s | %s | %s |' % (a, '通過' if ok else '**未通過**', b) for a, ok, b in checks] + \
            ['', '## 5 秒內的最大偏移', '',
             '| 起始姿態 | G2 (N·m) | G3 (N·m) | s | θ2 (°) | θ3 (°) | 其餘關節最大 (°) |',
             '|---|---|---|---|---|---|---|'] + table + ['', '靜態檢查（URDF 位能差分對 Python 的 G(Θ)）見 '
             '`src/puma560_description/test/test_urdf_dynamics.py`。', '']
    with open(os.path.join(RESULTS, 'acceptance_stage8.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines[4:]))
    ok = all(c[1] for c in checks)
    if ok:
        subprocess.call(['rm', '-r', tmp])
    else:
        print('原始資料保留在', tmp)
    return ok


def photos(data):
    from PyQt5 import QtCore, QtGui
    imgs = []
    for s in SCALES:
        cam = data[POSES[PHOTO_POSE], s][1]
        img = QtGui.QImage(os.path.join(cam, sorted(os.listdir(cam))[-1]))
        imgs.append(img.scaledToWidth(800, QtCore.Qt.SmoothTransformation))
    out = QtGui.QImage(3 * 800 + 40, imgs[0].height(), QtGui.QImage.Format_RGB888)
    out.fill(QtCore.Qt.white)
    p = QtGui.QPainter(out)
    for i, img in enumerate(imgs):
        p.drawImage(i * 820, 0, img)
    p.end()
    out.save(os.path.join(RESULTS, 'fig8_gazebo.png'))


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
