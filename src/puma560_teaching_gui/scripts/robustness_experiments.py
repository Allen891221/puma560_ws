#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
延伸實驗：隨機軌跡（圖 9）、分開改參數（圖 10）、PD 增益（圖 11）。

    python3 robustness_experiments.py              重新模擬並畫圖
    python3 robustness_experiments.py --plot-only  由 table2_robustness.csv 重畫

需先 source install/setup.bash（自我碰撞檢查要讀 URDF）。所有設定都是本專案自訂。
"""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

from common import AQUA, BLUE, ORANGE, RESULTS, WIDTH, load_yaml, np, plt, save_csv, save_figure  # noqa: E402
from puma560_teaching_gui.dynamics.controllers import Controller, pd_gains  # noqa: E402
from puma560_teaching_gui.dynamics.model import PumaDynamics  # noqa: E402
from puma560_teaching_gui.dynamics.simulate import simulate_tracking  # noqa: E402
from puma560_teaching_gui.dynamics.trajectory import QuinticTrajectory  # noqa: E402

CFG = load_yaml('simulation_params.yaml')
SEED, N_TRAJ, DURATION, MAX_SPEED = 20261226, 30, 2.0, 3.0
HOLD = 2.0                       # 停留時間；比階段 6 的 1 秒長，讓低增益也能停穩
ERRORS = (-20, -10, 10, 20)      # %
GAINS = (0.5, 1.0, 2.0)          # Kp 倍率；Kv 乘 √倍率，阻尼比不變
KINDS = ('P0', 'P1', 'P2')
PARAMS = {'mass': '質量', 'com': '質心', 'inertia': '連桿慣性', 'motor': '馬達慣性'}
N_CONV = 10                      # 收斂檢查用前幾條軌跡
STEADY_TOL = 0.01                # mm；「只改慣性時穩態誤差幾乎不變」的門檻，執行前訂定
CSV = 'table2_robustness.csv'
COMMAND = 'source install/setup.bash\npython3 src/puma560_teaching_gui/scripts/robustness_experiments.py'
STYLE = {'P0': (BLUE, '-', 'o'), 'P1': (ORANGE, '--', 's'), 'P2': (AQUA, '-.', '^')}
METRICS = ['tip_rms', 'tip_max', 'tip_steady', 'joint_rms', 'joint_steady', 'end_speed'] + \
          ['tau%d' % j for j in range(1, 7)]
HEADER = ['控制器', '出錯的參數', '模型誤差 (%)', 'Kp 倍率', '控制週期倍率', '軌跡編號',
          '腕心運動 RMS (mm)', '腕心運動最大 (mm)', '腕心穩態 (mm)', '六軸合計運動 RMS (°)',
          '六軸合計穩態 (°)', '結束時最大關節速度 (°/s)'] + ['關節%d 最大力矩 (N·m)' % j for j in range(1, 7)]


def real_limits():
    lim = load_yaml('joint_limits.yaml')['real']
    return np.radians([lim['joint_%d' % j] for j in range(1, 7)])


def make_trajectories(n, collision):
    """起終點在 real 範圍內均勻抽樣；淘汰超速、會自撞的，直到湊滿 n 條。"""
    rng, lim, out, dropped = np.random.default_rng(SEED), real_limits(), [], {'超速': 0, '自撞': 0}
    while len(out) < n:
        q0, qf = rng.uniform(lim[:, 0], lim[:, 1], (2, 6))
        tr = QuinticTrajectory(q0, qf, DURATION)
        if tr.peak_velocity().max() > MAX_SPEED:
            dropped['超速'] += 1
        elif collision.on_path(np.array([tr(t)[0] for t in np.linspace(0, DURATION, 401)])):
            dropped['自撞'] += 1
        else:
            out.append((q0, qf))
    return out, dropped


def run(job):
    """job = ((控制器, 參數, 誤差 %, Kp 倍率, 週期倍率, 軌跡編號), q0, qf)"""
    (kind, param, pct, gain, half, _), q0, qf = job
    ct, real, f = CFG['control'], PumaDynamics(), 1 + pct / 100
    hat = {'none': real, 'all': real.scaled(f)}.get(param) or real.perturbed(**{param: f})
    # 所有軌跡共用階段 6 起點姿態算出的同一組增益，不隨各條起點重算
    Kp, Kv = pd_gains(real, np.radians(CFG['trajectory']['start_deg']), ct['Kp'], ct['Kv'])
    ctrl = Controller(kind, hat, Kp * gain, Kv * np.sqrt(gain), ct['Kp'], ct['Kv'])
    r = simulate_tracking(real, ctrl, QuinticTrajectory(q0, qf, DURATION), ct['period'] * half,
                          ct['substeps'], HOLD, ct['steady_window'])
    x = r.metrics
    return [x['tip_rms'], x['tip_max'], x['tip_steady'], float(np.sqrt(np.mean(x['joint_rms']**2))),
            float(np.sqrt(np.mean(x['joint_steady']**2))), float(np.degrees(np.abs(r.qd[-1]).max()))] + \
        [float(v) for v in x['tau_max']]


def all_keys():
    cases = [(k, 'none', 0, g, 1) for k in KINDS for g in GAINS]
    cases += [(k, 'all', e, 1.0, 1) for k in KINDS[1:] for e in ERRORS]
    cases += [(k, 'all', e, g, 1) for k in KINDS[1:] for e in (-20, 20) for g in GAINS if g != 1.0]
    # P1 只用到 Ĝ，連桿慣性、馬達慣性不影響它（見 test_robustness.py），不重跑
    cases += [('P1', p, e, 1.0, 1) for p in ('mass', 'com') for e in ERRORS]
    cases += [('P2', p, e, 1.0, 1) for p in PARAMS for e in ERRORS]
    return [c + (i,) for c in cases for i in range(N_TRAJ)] + \
           [(k, 'none', 0, 1.0, 0.5, i) for k in KINDS for i in range(N_CONV)]


def simulate():
    from puma560_teaching_gui.self_collision import SelfCollision
    trajs, dropped = make_trajectories(N_TRAJ, SelfCollision.from_package())
    save_csv('robustness_trajectories.csv',
             ['軌跡編號'] + ['起點 θ%d (°)' % j for j in range(1, 7)] + ['終點 θ%d (°)' % j for j in range(1, 7)]
             + ['最大關節速度 (rad/s)', '抽樣時累計淘汰：超速', '抽樣時累計淘汰：自撞'],
             [[i + 1] + [float(v) for v in np.degrees(np.r_[q0, qf])]
              + [float(QuinticTrajectory(q0, qf, DURATION).peak_velocity().max()), dropped['超速'], dropped['自撞']]
              for i, (q0, qf) in enumerate(trajs)])
    keys = sorted(all_keys(), key=lambda k: k[4])
    jobs, t0, rows = [(k, *trajs[k[5]]) for k in keys], time.time(), []
    with ProcessPoolExecutor(max(1, min(12, (os.cpu_count() or 2) - 2))) as pool:
        for i, (k, v) in enumerate(zip(keys, pool.map(run, jobs, chunksize=2))):
            rows.append(list(k[:5]) + [k[5] + 1] + v)
            if i % 100 == 99:
                print('%d／%d，%.0f 秒' % (i + 1, len(keys), time.time() - t0), flush=True)
    save_csv(CSV, HEADER, sorted(rows, key=lambda r: tuple(map(str, r[:5])) + (r[5],)))


def load():
    data = {}
    with open(os.path.join(RESULTS, CSV), encoding='utf-8-sig') as f:
        for r in list(csv.reader(f))[1:]:
            data.setdefault((r[0], r[1], int(r[2]), float(r[3]), float(r[4])), {})[int(r[5])] = \
                [float(v) for v in r[6:]]
    return {k: np.array([v[i] for i in sorted(v)]) for k, v in data.items()}


def stats(x):
    return np.percentile(x, 25), np.median(x), np.percentile(x, 75), np.max(x)


def errbar(ax, x, y, **kw):
    q1, md, q3, _ = np.array([stats(v) for v in y]).T
    c = kw.pop('color')
    ax.errorbar(x, md, yerr=[md - q1, q3 - md], color=c, elinewidth=0.9, capsize=2.5, ms=4.5, clip_on=False, zorder=3, **kw)


def main():
    if '--plot-only' not in sys.argv:
        simulate()
    D = load()

    def get(key, kind, param='none', pct=0, gain=1.0, half=1.0):
        if kind == 'P0' or pct == 0 or (kind == 'P1' and param in ('inertia', 'motor')):
            param, pct = 'none', 0
        return D[(kind, param, pct, gain, half)][:, METRICS.index(key)]

    with open(os.path.join(RESULTS, 'robustness_trajectories.csv'), encoding='utf-8-sig') as f:
        last = list(csv.DictReader(f))[-1]
    common = ['%d 條隨機軌跡（亂數種子 %d），五次多項式，各 %g 秒，結束後停留 %g 秒；所有條件用相同的軌跡'
              % (N_TRAJ, SEED, DURATION, HOLD),
              '起終點在 `joint_limits.yaml` 的 real 範圍內均勻抽樣（該範圍未對照原廠手冊）；'
              '淘汰最大速度超過 %g rad/s 的 %s 條、會自我碰撞的 %s 條'
              % (MAX_SPEED, last['抽樣時累計淘汰：超速'], last['抽樣時累計淘汰：自撞']),
              '所有軌跡共用同一組 PD 增益：階段 6 起點姿態的 Kp = 100·M_ii、Kv = 20·M_ii',
              '控制器模型與手臂使用相同方程式結構，沒有摩擦、感測雜訊、馬達延遲與力矩上限',
              '腕心指 {6} 原點，不受關節 4～6 的誤差影響；六軸合計的關節誤差見 `%s`' % CSV]

    # ================= 統計表 =================
    rows = []

    def table(exp, kind, param, pct, gain):
        for key, name in (('tip_rms', '腕心運動 RMS (mm)'), ('tip_steady', '腕心穩態 (mm)'),
                          ('joint_rms', '六軸合計運動 RMS (°)'), ('joint_steady', '六軸合計穩態 (°)')):
            x = get(key, kind, param, pct, gain)
            row = [exp, kind, PARAMS.get(param, '質量與連桿慣性'), pct, gain, name] + [float(v) for v in stats(x)]
            better = {'P1': 'P0', 'P2': 'P1'}.get(kind)
            if kind == 'P2' and 'steady' in key:
                better = None          # 靜止時 P1、P2 的力矩相同，差別只是捨入，不比勝負
            rows.append(row + ([better, int((x < get(key, better, param, pct, gain)).sum()), N_TRAJ]
                               if better else ['', '', N_TRAJ]))
    for e in sorted(ERRORS + (0,)):
        for k in KINDS:
            table('1 隨機軌跡', k, 'all', e, 1.0)
    for p in PARAMS:
        for e in ERRORS:
            for k in KINDS[1:]:
                table('2 分開改參數', k, p, e, 1.0)
    for g in GAINS:
        for e in (-20, 0, 20):
            for k in KINDS:
                table('3 PD 增益', k, 'all', e, g)
    save_csv('table3_robustness_summary.csv',
             ['實驗', '控制器', '出錯的參數', '模型誤差 (%)', 'Kp 倍率', '指標', '第一四分位', '中位數',
              '第三四分位', '最差值', '比較對象', '優於比較對象的條數', '總條數'], rows)

    # ================= 圖 9 =================
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3))
    levels = sorted(ERRORS + (0,))
    for ax, key, title in zip(axes, ('tip_rms', 'tip_steady'), ('運動中 RMS', '穩態')):
        for i, k in enumerate(KINDS):
            c = STYLE[k][0]
            b = ax.boxplot([get(key, k, 'all', e) for e in levels], positions=np.arange(5) + (i - 1) * 0.27,
                           widths=0.22, whis=(0, 100), patch_artist=True, manage_ticks=False,
                           medianprops=dict(color='#191919', lw=1.2), whiskerprops=dict(color=c),
                           capprops=dict(color=c), boxprops=dict(facecolor=c, edgecolor=c, alpha=0.75,
                                                                 hatch=['', '///', '...'][i]))
            b['boxes'][0].set_label({'P0': 'P0 PD', 'P1': 'P1 PD＋重力前饋', 'P2': 'P2 PD＋完整前饋'}[k])
        ax.set_xticks(range(5), ['%+d' % e if e else '0' for e in levels])
        ax.set_xlabel('質量與連桿慣性的誤差 (%)')
        ax.set_ylabel('腕心誤差 (mm)')
        ax.set_title(title, loc='left')
        ax.set_ylim(bottom=0)
        ax.grid(axis='x', visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=3)
    facts = []
    for e in levels:
        a, b, c = (get('tip_rms', k, 'all', e) for k in KINDS)
        facts.append('誤差 %s%%：運動 RMS 中位數［四分位數］最差值為 ' % ('%+d' % e if e else '0') + '；'.join(
            '%s %.3g［%.3g～%.3g］%.3g mm' % ((k,) + tuple(np.array(stats(x))[[1, 0, 2, 3]]))
            for k, x in zip(KINDS, (a, b, c)))
            + '。P2 優於 P1：%d/%d 條；P1 優於 P0：%d/%d 條' % ((c < b).sum(), N_TRAJ, (b < a).sum(), N_TRAJ))
    a, b = get('tip_rms', 'P2')[:N_CONV], get('tip_rms', 'P2', half=0.5)
    facts.append('模型正確時，P2 的殘差在控制週期由 1 ms 減為 0.5 ms 後變為 %.3f～%.3f 倍（前 %d 條軌跡），'
                 '所以殘差主要來自控制週期（每個週期內力矩固定）' % ((b / a).min(), (b / a).max(), N_CONV))
    save_figure(fig, 'fig9_random_trajectories', '圖 9：30 條隨機軌跡的腕心誤差分布',
                common + ['方塊為四分位範圍，黑線為中位數，上下線到最小值與最差值'], facts, COMMAND)

    # ================= 圖 10 =================
    look = {'mass': ('#6a3d9a', '-', 'o'), 'com': ('#d6336c', '--', 's'),
            'inertia': ('#1f7a8c', '-.', '^'), 'motor': ('#a66a00', ':', 'D')}
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.0), sharex=True, sharey='row')
    for r, (key, title) in enumerate((('tip_rms', '運動中 RMS'), ('tip_steady', '穩態'))):
        for ax, k in zip(axes[r], ('P1', 'P2')):
            for i, p in enumerate(PARAMS):
                c, ls, mk = look[p]
                errbar(ax, np.array(levels) + (i - 1.5) * 1.1, [get(key, k, p, e) for e in levels],
                       color=c, ls=ls, marker=mk, label=PARAMS[p])
            ax.set_title('%s：%s' % (k, title), loc='left')
            ax.set_xticks(levels, ['%+d' % e if e else '0' for e in levels])
            ax.set_ylim(bottom=0)
        axes[r][0].set_ylabel('腕心誤差 (mm)')
    for ax in axes[1]:
        ax.set_xlabel('單一類參數的誤差 (%)')
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc='outside upper center', ncol=4)
    facts = []
    for p in PARAMS:
        for k in ('P1', 'P2'):
            facts.append('%s、只有%s出錯：運動 RMS 中位數 ' % (k, PARAMS[p]) + '、'.join(
                '%+d%% 為 %.3g' % (e, np.median(get('tip_rms', k, p, e))) for e in ERRORS)
                + ' mm；穩態中位數 ' + '、'.join('%+d%% 為 %.3g' % (e, np.median(get('tip_steady', k, p, e)))
                                              for e in ERRORS) + ' mm')
    save_figure(fig, 'fig10_parameter_sensitivity', '圖 10：四類參數分開出錯時的腕心誤差', common + [
        '點為中位數，誤差線為四分位範圍；為避免重疊，四類參數的橫軸位置略為錯開',
        '改質量時，對質心的慣性張量保持不變',
        '改質心時，ⁱP_Ci 以 {i} 原點為基準等比例縮放；原本為 0 的分量（例如 link 5）仍為 0',
        'P1 只使用重力項，連桿慣性與馬達慣性不影響它，所以這兩條線與模型正確時相同'], facts, COMMAND)

    # ================= 圖 11 =================
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.6), sharex=True, sharey='row')
    for r, (key, title) in enumerate((('tip_rms', '運動中 RMS'), ('tip_steady', '穩態'))):
        for ax, e in zip(axes[r], (-20, 0, 20)):
            for i, k in enumerate(KINDS):
                c, ls, mk = STYLE[k]
                errbar(ax, np.arange(3) + (i - 1) * 0.07, [get(key, k, 'all', e, g) for g in GAINS],
                       color=c, ls=ls, marker=mk,
                       label={'P0': 'P0 PD', 'P1': 'P1 PD＋重力前饋', 'P2': 'P2 PD＋完整前饋'}[k])
            ax.set_title('%s，模型誤差 %s%%' % (title, '%+d' % e if e else '0'), loc='left', fontsize=8)
            ax.set_xticks(range(3), ['0.5', '1', '2'])
            ax.set_ylim(bottom=0)
        axes[r][0].set_ylabel('腕心誤差 (mm)')
    for ax in axes[1]:
        ax.set_xlabel('Kp 倍率（Kv 乘 √倍率）')
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc='outside upper center', ncol=3)
    facts = []
    for e in (-20, 0, 20):
        for g in GAINS:
            a, b, c = (get('tip_rms', k, 'all', e, g) for k in KINDS)
            s = [np.median(get('tip_steady', k, 'all', e, g)) for k in KINDS]
            facts.append('誤差 %s%%、Kp ×%g：運動 RMS 中位數 P0 %.3g、P1 %.3g、P2 %.3g mm；穩態中位數 '
                         'P0 %.3g、P1 %.3g、P2 %.3g mm；P2 優於 P1：%d/%d 條；P1 優於 P0：%d/%d 條'
                         % ('%+d' % e if e else '0', g, np.median(a), np.median(b), np.median(c), *s, (c < b).sum(), N_TRAJ,
                            (b < a).sum(), N_TRAJ))
    save_figure(fig, 'fig11_pd_gains', '圖 11：PD 增益對三種控制器的影響', common + [
        'Kp 乘 0.5、1、2 時，Kv 分別乘 √0.5、1、√2，阻尼比不變',
        '點為中位數，誤差線為四分位範圍；模型誤差為質量與連桿慣性同乘'], facts, COMMAND)

    # ================= 檢查 =================
    checks = []
    for p in ('inertia', 'motor'):
        d = max(np.abs(get('tip_steady', 'P2', p, e) - get('tip_steady', 'P2')).max() for e in ERRORS)
        checks.append(('只改%s時，P2 腕心穩態誤差的變化 < %g mm' % (PARAMS[p], STEADY_TOL), d < STEADY_TOL,
                       '30 條、4 種誤差中最大變化 %.3g mm（只改質量時為 %.3g mm）' % (
                           d, max(np.abs(get('tip_steady', 'P2', 'mass', e) - get('tip_steady', 'P2')).max()
                                  for e in ERRORS))))
    v = max(x[:, METRICS.index('end_speed')].max() for x in D.values())
    checks.append(('停留結束時手臂已停穩（關節速度 < 0.01°/s）', v < 0.01, '所有模擬最大 %.3g °/s' % v))
    for k in KINDS:
        a, b = get('tip_rms', k)[:N_CONV], get('tip_rms', k, half=0.5)
        # P0、P1：變化 < 1%；P2 的誤差來自「週期內力矩固定」，應隨週期減半而減半（同階段 6 的準則）
        r = b / a
        ok = (np.abs(r - 1) < 0.01).all() if k != 'P2' else (np.abs(r - 0.5) < 0.05).all()
        checks.append(('控制週期減半後收斂：%s' % k, ok, '前 %d 條軌跡的誤差比為 %.4g～%.4g' % (N_CONV, r.min(), r.max())))
    lim = PumaDynamics().max_torque
    peak = np.max([x[:, -6:].max(axis=0) for x in D.values()], axis=0)
    lines = ['# 延伸實驗的檢查結果', '', '由 `scripts/robustness_experiments.py` 自動產生。', '',
             '| 項目 | 結果 | 數值 |', '|---|---|---|'] + \
            ['| %s | %s | %s |' % (n, '通過' if ok else '**未通過**', d) for n, ok, d in checks] + \
            ['', '## 最大力矩（所有模擬中的最大值）', '', '| 關節 | 模擬 (N·m) | 論文 Table 7 上限 (N·m) |',
             '|---|---|---|'] + ['| %d | %.4g | %.4g%s |' % (j + 1, peak[j], lim[j], '（超過）' if peak[j] > lim[j] else '')
                                for j in range(6)] + ['', '模擬沒有加力矩上限，此表只供對照。', '']
    with open(os.path.join(RESULTS, 'robustness_checks.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))
    return all(ok for _, ok, _ in checks)


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
