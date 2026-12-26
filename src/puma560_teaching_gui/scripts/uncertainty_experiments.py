#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
延伸實驗 2：文獻誤差抽樣（圖 12）與庫倫摩擦（圖 13）。沿用延伸實驗 1 的 30 條隨機軌跡與增益。

    python3 uncertainty_experiments.py              重新模擬並畫圖
    python3 uncertainty_experiments.py --plot-only  由 CSV 重畫

需先 source install/setup.bash。
"""
import copy
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import robustness_experiments as rx
from common import RESULTS, WIDTH, load_yaml, np, plt, save_csv, save_figure
from batch_sim import BatchModel, simulate
from puma560_teaching_gui.dynamics.controllers import pd_gains
from puma560_teaching_gui.dynamics.model import PumaDynamics

SEED, N_SETS = 20261227, 100
# all、mass：link 4～6 的質量總和限制在手腕量測誤差內；*_free：各連桿質量獨立抽樣，作為對照
CATS = {'all': '全部', 'mass': '質量', 'com': '質心', 'inertia': '連桿慣性', 'motor': '馬達慣性',
        'all_free': '全部（獨立抽樣）', 'mass_free': '質量（獨立抽樣）'}
SINGLE = ('mass', 'com', 'inertia', 'motor')
LEVELS = (-20, -10, 0, 10, 20)
KINDS = ('P0', 'P1', 'P2')
CSV_U, CSV_F = 'table4_uncertainty.csv', 'table6_friction.csv'
COMMAND = 'source install/setup.bash\npython3 src/puma560_teaching_gui/scripts/uncertainty_experiments.py'
KEYS = ['tip_rms', 'tip_max', 'tip_steady', 'joint_rms', 'joint_steady', 'end_speed']
NAMES = ['腕心運動 RMS (mm)', '腕心運動最大 (mm)', '腕心穩態 (mm)', '六軸合計運動 RMS (°)', '六軸合計穩態 (°)',
         '結束時最大關節速度 (°/s)'] + ['關節%d 最大力矩 (N·m)' % j for j in range(1, 7)]
CHUNK = 500


def tolerances():
    d, num = load_yaml('dynamics_params.yaml'), lambda v: 0.0 if v is None else float(v)
    rows = sorted(d['tolerance'], key=lambda r: r['i'])
    return {'mass': np.array([num(r['m']) for r in rows]),
            'com': np.array([[num(v) for v in (r['Pc'] or [None] * 3)] for r in rows]),
            'inertia': np.array([[num(v) for v in r['I_diag']] for r in rows]),
            'motor': np.array(d['motor_tolerance'], dtype=float)}


def wrist_masses():
    """(N_SETS, 3)：link 4～6 的質量誤差。在各自 ±標示誤差內均勻抽樣，只留下總和符合手腕量測值者（拒絕抽樣）。"""
    w, base, t = load_yaml('dynamics_params.yaml')['wrist_mass'], PumaDynamics().m[3:], tolerances()['mass'][3:]
    rng, out = np.random.default_rng(SEED + 1), []
    while len(out) < N_SETS:
        d = rng.uniform(-1, 1, 3) * t
        if abs((base + d).sum() - w['value']) <= w['tolerance']:
            out.append(d)
    return np.array(out)


def sample_models(cat):
    """N_SETS 組控制器模型。各參數獨立、在 ±標示誤差內均勻分布（自訂假設）；cat 以外的類別保持原值。

    每次都抽全部的亂數，所以「只改一類」和「全部一起改」用的是同一組抽樣；
    有無手腕總質量限制只差在 link 4～6 的質量。
    """
    wrist, free = wrist_masses(), cat.endswith('_free')
    cat = cat.replace('_free', '')
    rng, tol, base, out = np.random.default_rng(SEED), tolerances(), PumaDynamics(), []
    for n in range(N_SETS):
        d = {k: rng.uniform(-1, 1, t.shape) * t for k, t in tol.items()}
        if not free:
            d['mass'][3:] = wrist[n]
        x, use = copy.deepcopy(base), lambda k: d[k] if cat in ('all', k) else 0.0 * d[k]
        x.m = base.m + use('mass')
        x.Pc = list(np.array(base.Pc) + use('com'))
        x.Ic = [I + np.diag(e) for I, e in zip(base.Ic, use('inertia'))]
        x.motor_inertia = base.motor_inertia + use('motor')
        out.append(x)
    return out


def run(job):
    """job = (控制器, [模型], q0 (6, N), qf, 是否有摩擦, 控制週期倍率)"""
    kind, hats, q0, qf, friction, half = job
    ct, real = rx.CFG['control'], PumaDynamics()
    Kp, Kv = pd_gains(real, np.radians(rx.CFG['trajectory']['start_deg']), ct['Kp'], ct['Kv'])
    fc = np.array(load_yaml('dynamics_params.yaml')['motors']['break_away_torque']) if friction else None
    r = simulate(BatchModel.from_models([real] * q0.shape[1]), BatchModel.from_models(hats), kind, Kp, Kv,
                 q0, qf, rx.DURATION, rx.HOLD, ct['period'] * half, ct['steady_window'], fc, ct['substeps'])
    return np.vstack([r[k] for k in KEYS] + [r['tau_max']]).T


def run_all(only=None):
    """only：只重算抽樣實驗的這幾類，其餘沿用既有 CSV。"""
    from puma560_teaching_gui.self_collision import SelfCollision
    trajs, _ = rx.make_trajectories(rx.N_TRAJ, SelfCollision.from_package())
    Q0, QF = (np.array([t[i] for t in trajs]).T for i in (0, 1))
    nominal, jobs, labels = PumaDynamics(), [], []

    def add(kind, labs, hats, friction=False, half=1, n=rx.N_TRAJ):
        """labs、hats 一一對應；每個模型跑前 n 條軌跡，切成每批 CHUNK 組。"""
        full = [(lab + (i,), hat, i) for lab, hat in zip(labs, hats) for i in range(n)]
        for a in range(0, len(full), CHUNK):
            part = full[a:a + CHUNK]
            idx = [p[2] for p in part]
            jobs.append((kind, [p[1] for p in part], Q0[:, idx], QF[:, idx], friction, half))
            labels.append([p[0] for p in part])
    for cat in only or CATS:
        for kind in ('P1', 'P2'):
            if kind == 'P1' and cat in ('inertia', 'motor'):
                continue                              # P1 只用 Ĝ，不受這兩類影響
            add(kind, [('U', kind, cat, s + 1) for s in range(N_SETS)], sample_models(cat))
    for friction in () if only else (False, True):
        for kind in KINDS:
            levels = LEVELS if kind != 'P0' else (0,)
            add(kind, [('F', kind, int(friction), e, 1) for e in levels],
                [nominal.scaled(1 + e / 100) for e in levels], friction)
            add(kind, [('F', kind, int(friction), 0, 0.5)], [nominal], friction, 0.5, rx.N_CONV)
    t0, rows = time.time(), {'U': [], 'F': []}
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][2].shape[1] * (1 + jobs[i][4]) / jobs[i][5])
    with ProcessPoolExecutor(max(1, min(12, (os.cpu_count() or 2) - 2))) as pool:
        for i, res in zip(order, pool.map(run, [jobs[i] for i in order])):
            for lab, v in zip(labels[i], res):
                rows[lab[0]].append(list(lab[1:-1]) + [lab[-1] + 1] + [float(x) for x in v])
    print('%d 組模擬，%.0f 秒' % (sum(map(len, labels)), time.time() - t0))
    if only:
        with open(os.path.join(RESULTS, CSV_U), encoding='utf-8-sig') as f:
            rows['U'] += [r[:2] + [int(r[2]), int(r[3])] + r[4:] for r in list(csv.reader(f))[1:] if r[1] not in only]
    key = lambda r: tuple(map(str, r[:2])) + tuple(r[2:5])      # noqa: E731
    save_csv(CSV_U, ['控制器', '有誤差的參數', '抽樣編號', '軌跡編號'] + NAMES,
             sorted(rows['U'], key=lambda r: (r[0], r[1], r[2], r[3])))
    if not only:
        save_csv(CSV_F, ['控制器', '有摩擦', '模型誤差 (%)', '控制週期倍率', '軌跡編號'] + NAMES,
                 sorted(rows['F'], key=key))
    tol, base = tolerances(), nominal
    names, values = [], []
    for j in range(6):
        for k, lab, b in (('mass', 'm', base.m[j]),):
            names.append((k, 'link %d m (kg)' % (j + 1), b, tol[k][j]))
        for a, ax in enumerate('xyz'):
            names.append(('com', 'link %d Pc_%s (m)' % (j + 1, ax), base.Pc[j][a], tol['com'][j, a]))
            names.append(('inertia', 'link %d I%s%s (kg·m²)' % (j + 1, ax, ax), base.Ic[j][a, a], tol['inertia'][j, a]))
        names.append(('motor', '關節 %d 馬達慣性 (kg·m²)' % (j + 1), base.motor_inertia[j], tol['motor'][j]))
    values = [[CATS[k], n, float(b), float(t), float(100 * t / abs(b)) if b else ''] for k, n, b, t in names if t > 0]
    save_csv('uncertainty_tolerances.csv', ['類別', '參數', '標稱值', '論文標示誤差 ±', '相對誤差 ± (%)'], values)


def load(name, nkey):
    data = {}
    with open(os.path.join(RESULTS, name), encoding='utf-8-sig') as f:
        for r in list(csv.reader(f))[1:]:
            data.setdefault(tuple(r[:nkey]), []).append([float(v) for v in r[nkey:]])
    return {k: np.array(v) for k, v in data.items()}


def q5(x):
    return [float(v) for v in np.percentile(x, [25, 50, 75, 95, 100])]


def main():
    if '--plot-only' not in sys.argv:
        run_all()
    U, F = load(CSV_U, 2), load(CSV_F, 4)      # U 的列：抽樣編號、軌跡編號、指標；F 的列：軌跡編號、指標
    base = rx.load()

    def u(key, kind, cat):
        if kind == 'P1' and cat in ('inertia', 'motor'):       # 與模型正確時相同
            return np.tile(base[('P1', 'none', 0, 1.0, 1.0)][:, rx.METRICS.index(key)], N_SETS)
        x = U[(kind, cat)]
        assert (x[:, 0] == np.repeat(np.arange(N_SETS) + 1, rx.N_TRAJ)).all()
        return x[:, 2 + KEYS.index(key)]

    def f(key, kind, friction, pct=0, half='1'):
        return F[(kind, str(friction), '0' if kind == 'P0' else str(pct), half)][:, 1 + KEYS.index(key)]

    # ================= 統計表 =================
    metrics = [(KEYS[i], NAMES[i]) for i in (0, 2, 3, 4)]
    rows = []
    for cat in CATS:
        for kind in ('P1', 'P2'):
            for key, name in metrics:
                rows.append([CATS[cat], kind, name] + q5(u(key, kind, cat)))
    save_csv('table5_uncertainty_summary.csv', ['有誤差的參數', '控制器', '指標', '第一四分位', '中位數', '第三四分位',
                                               '第 95 百分位', '最差值'], rows)
    rows = []
    for fr in (0, 1):
        for e in LEVELS:
            for kind in KINDS:
                for key, name in metrics:
                    rows.append(['有' if fr else '無', e, kind, name] + q5(f(key, kind, fr, e)))
    save_csv('table7_friction_summary.csv', ['摩擦', '模型誤差 (%)', '控制器', '指標', '第一四分位', '中位數', '第三四分位',
                                            '第 95 百分位', '最差值'], rows)

    common = ['軌跡與增益沿用圖 9：同樣 %d 條隨機軌跡，各 %g 秒，停留 %g 秒，所有軌跡共用同一組 PD 增益'
              % (rx.N_TRAJ, rx.DURATION, rx.HOLD),
              '被控手臂使用論文標稱值；腕心指 {6} 原點，不受關節 4～6 的誤差影響']

    # ================= 圖 12 =================
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.0), sharey=True)
    items = [('P1', 'all'), ('P2', 'all'), ('P2', 'mass'), ('P2', 'com'), ('P2', 'motor'), ('P2', 'inertia'),
             ('P2', 'all_free'), ('P2', 'mass_free')]
    for ax, key, title in zip(axes, ('tip_rms', 'tip_steady'), ('運動中 RMS', '穩態')):
        for i, (k, c) in enumerate(items):
            col = rx.STYLE[k][0] if not c.endswith('_free') else '#8a8a8a'     # 灰色為對照
            ax.boxplot([u(key, k, c)], positions=[i], widths=0.6, whis=(5, 95), vert=False, patch_artist=True,
                       showfliers=False, manage_ticks=False, medianprops=dict(color='#191919', lw=1.2),
                       whiskerprops=dict(color=col), capprops=dict(color=col),
                       boxprops=dict(facecolor=col, edgecolor=col, alpha=0.75, hatch='///' if k == 'P1' else ''))
            ax.plot(u(key, k, c).max(), i, marker='x', color=col, ms=4, clip_on=False)
        ax.set_yticks(range(len(items)), ['P1 全部', 'P2 全部'] + ['P2 只有%s' % CATS[c] for _, c in items[2:6]] +
                      ['對照：P2 全部', '對照：P2 只有質量'])
        ax.axhline(5.5, color='#bbbbbb', lw=0.8, ls='--')
        ax.set_xlabel('腕心誤差 (mm)')
        ax.set_title(title, loc='left')
        ax.set_xlim(left=0)
        ax.grid(axis='y', visible=False)
    axes[0].invert_yaxis()
    a, b = u('tip_rms', 'P1', 'all'), u('tip_rms', 'P2', 'all')
    per_set = (b < a).reshape(N_SETS, -1).sum(axis=1)
    facts = []
    for k, c in [(k, c) for c in CATS for k in ('P1', 'P2')]:
        r, s = q5(u('tip_rms', k, c)), q5(u('tip_steady', k, c))
        facts.append('%s、%s有誤差：運動 RMS 中位數 %.3g［%.3g～%.3g］、第 95 百分位 %.3g、最差 %.3g mm；'
                     '穩態中位數 %.3g、第 95 百分位 %.3g、最差 %.3g mm'
                     % (k, CATS[c] + ('參數' if c == 'all' else ''), r[1], r[0], r[2], r[3], r[4], s[1], s[3], s[4]))
    fa, fb = u('tip_rms', 'P1', 'all_free'), u('tip_rms', 'P2', 'all_free')
    facts.append('對照（獨立抽樣、全部參數有誤差）：P2 的運動 RMS 小於 P1：%d/%d 組' % ((fb < fa).sum(), len(fa)))
    facts.append('全部參數有誤差時，P2 的運動 RMS 小於 P1：%d/%d 組；%d 組抽樣中，每組在 %d 條軌跡中勝出 %d～%d 條'
                 % ((b < a).sum(), len(a), N_SETS, rx.N_TRAJ, per_set.min(), per_set.max()))
    for key, name in (('tip_rms', '腕心運動 RMS'), ('joint_rms', '六軸合計運動 RMS'), ('tip_steady', '腕心穩態')):
        unit = 'mm' if key.startswith('tip') else '°'
        for mass in ('mass', 'mass_free'):
            rank = sorted((mass,) + SINGLE[1:], key=lambda c: -np.median(u(key, 'P2', c)))
            facts.append('P2 的影響排名（%s中位數%s）：' % (name, '' if mass == 'mass' else '，對照') + ' > '.join(
                '%s %.3g %s' % (CATS[c], np.median(u(key, 'P2', c)), unit) for c in rank))
    save_figure(fig, 'fig12_parameter_uncertainty', '圖 12：參數誤差取自文獻標示值時的腕心誤差', common + [
        '控制器模型的參數由 Armstrong 1986 標示的誤差抽樣，共 %d 組（亂數種子 %d），每組跑 %d 條軌跡' % (N_SETS, SEED, rx.N_TRAJ),
        '**抽樣分布是本專案的自訂假設**：在 ±標示誤差內均勻分布，除手腕總質量外互相獨立；論文沒有說明誤差的分布或相關性',
        'link 4～6 的質量總和限制在 1.24 ± 0.0224 kg（Table 4 Detached Wrist 的量測誤差 0.01 kg + 1%）。'
        '原文印為 2.24，與同表 6.04 − 4.80 = 1.24 等資料不符，判斷為誤植',
        '灰色對照：link 4～6 的質量各自在 ±25% 內獨立抽樣，不限制總和；其他參數的抽樣完全相同',
        '各參數的誤差見 `uncertainty_tolerances.csv`。link 1 的 Izz 論文沒有標示誤差，不抽樣；link 3 單獨的慣性'
        '沒有標示，採用含手腕量測值的誤差；link 4～6 質心原本為 0 的分量不抽樣',
        '「只有某類」時其餘參數為標稱值，且與「全部」使用同一組抽樣',
        '方塊為四分位範圍，黑線為中位數，上下線為第 5～95 百分位，× 為最差值',
        '排名反映「論文對該類參數標示的誤差有多大」，和圖 10 各類都錯 10%、20% 的比較不同',
        '%d 組來自 %d 個模型與 %d 條軌跡的組合，彼此不完全獨立' % (len(a), N_SETS, rx.N_TRAJ)], facts, COMMAND)

    # ================= 圖 13 =================
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), sharex=True, sharey='row')
    label = {'P0': 'P0 PD', 'P1': 'P1 PD＋重力前饋', 'P2': 'P2 PD＋完整前饋'}
    for r, (key, title) in enumerate((('tip_rms', '運動中 RMS'), ('tip_steady', '穩態'))):
        for fr, ax in enumerate(axes[r]):
            for i, k in enumerate(KINDS):
                c, ls, mk = rx.STYLE[k]
                rx.errbar(ax, np.array(LEVELS) + (i - 1) * 0.9, [f(key, k, fr, e) for e in LEVELS],
                          color=c, ls=ls, marker=mk, label=label[k])
            ax.set_title('%s，%s摩擦' % (title, '有' if fr else '無'), loc='left')
            ax.set_xticks(LEVELS, ['%+d' % e if e else '0' for e in LEVELS])
            ax.set_ylim(bottom=0)
        axes[r][0].set_ylabel('腕心誤差 (mm)')
    for ax in axes[1]:
        ax.set_xlabel('質量與連桿慣性的誤差 (%)')
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc='outside upper center', ncol=3)
    facts = []
    for fr in (0, 1):
        for e in LEVELS:
            x = [f('tip_rms', k, fr, e) for k in KINDS]
            s = [np.median(f('tip_steady', k, fr, e)) for k in KINDS]
            facts.append('%s摩擦、模型誤差 %s%%：運動 RMS 中位數 P0 %.3g、P1 %.3g、P2 %.3g mm；穩態中位數 P0 %.3g、P1 %.3g、'
                         'P2 %.3g mm；P2 優於 P1：%d/%d 條；P1 優於 P0：%d/%d 條'
                         % ('有' if fr else '無', '%+d' % e if e else '0', *[np.median(v) for v in x], *s,
                            (x[2] < x[1]).sum(), rx.N_TRAJ, (x[1] < x[0]).sum(), rx.N_TRAJ))
    fc = load_yaml('dynamics_params.yaml')['motors']['break_away_torque']
    save_figure(fig, 'fig13_friction', '圖 13：被控手臂加上庫倫摩擦後的腕心誤差', common + [
        '摩擦只加在被控手臂，控制器不知道也不補償',
        '各軸庫倫摩擦 %s N·m，取自 Armstrong 1986 Table 7 的 break-away torque（已對照原文）' % fc,
        '**這是近似**：break-away torque 是靜止起動所需的力矩，論文沒有給動摩擦。此處把它同時當作靜摩擦上限與動摩擦大小，'
        '不含黏滯摩擦、Stribeck 效應，也不隨負載或方向改變',
        '點為中位數，誤差線為四分位範圍；橫軸位置略為錯開以免重疊'], facts, COMMAND)

    # ================= 檢查 =================
    checks = []
    worst = max(np.abs(f(key, k, 0, e) / base[(k, 'none' if e == 0 or k == 'P0' else 'all', 0 if k == 'P0' else e,
                                               1.0, 1.0)][:, rx.METRICS.index(key)] - 1).max()
                for key in ('tip_rms', 'joint_rms') for k in KINDS for e in LEVELS)
    checks.append(('批次模擬（無摩擦）與圖 9 的原模擬器相符，相對差 < 1e-4', worst < 1e-4,
                   '最大相對差 %.2g（CSV 只存 6 位有效數字）' % worst))
    for c in ('inertia', 'motor'):
        d = u('tip_steady', 'P2', c).max()
        checks.append(('只有%s有誤差時，P2 腕心穩態誤差 < %g mm' % (CATS[c], rx.STEADY_TOL), d < rx.STEADY_TOL,
                       '最大 %.3g mm' % d))
    v = max(x[:, 2 + KEYS.index('end_speed')].max() for x in U.values())
    checks.append(('抽樣實驗停留結束時已停穩（< 0.01°/s）', v < 0.01, '最大 %.3g °/s' % v))
    v = max(x[:, 1 + KEYS.index('end_speed')].max() for x in F.values())
    checks.append(('摩擦實驗停留結束時已停穩（< 0.01°/s）', v < 0.01, '最大 %.3g °/s' % v))
    for k in KINDS:
        for key, name in (('tip_rms', '運動 RMS'), ('tip_steady', '穩態')):
            x, y = f(key, k, 1)[:rx.N_CONV], f(key, k, 1, half='0.5')
            d = np.abs(y / x - 1).max()
            checks.append(('有摩擦時，控制週期減半後 %s 的%s變化 < 1%%' % (k, name), d < 0.01, '前 %d 條最大 %.2g%%' % (rx.N_CONV, 100 * d)))
    lines = ['# 延伸實驗 2 的檢查結果', '', '由 `scripts/uncertainty_experiments.py` 自動產生。', '',
             '| 項目 | 結果 | 數值 |', '|---|---|---|'] + \
            ['| %s | %s | %s |' % (n, '通過' if ok else '**未通過**', d) for n, ok, d in checks] + ['']
    with open(os.path.join(RESULTS, 'uncertainty_checks.md'), 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(lines))
    print('\n'.join(lines))
    return all(ok for _, ok, _ in checks)


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
