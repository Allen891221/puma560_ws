#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""階段 6：實驗 A～D、驗收檢查、圖 3～5、表 1、容忍度分析。各組實驗平行執行。"""
import os
from concurrent.futures import ProcessPoolExecutor

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # 每個行程只用一個執行緒，避免互搶 CPU

from common import (AQUA, BLUE, INK, ORANGE, RESULTS, WIDTH, load_yaml, np, plt, save_csv,  # noqa: E402
                    save_figure)
from puma560_teaching_gui.dynamics.controllers import KINDS, NAMES  # noqa: E402
from puma560_teaching_gui.dynamics.model import PumaDynamics  # noqa: E402
from puma560_teaching_gui.dynamics.simulate import run_case  # noqa: E402

CFG = load_yaml('simulation_params.yaml')
STYLE = {'P0': (BLUE, '-', 'o'), 'P1': (ORANGE, '--', 's'), 'P2': (AQUA, '-.', '^'),
         'P3': (INK, ':', 'D')}


def run(job):
    """job = (控制器, 軌跡時間, 模型倍率, 負載 kg, 控制週期倍率, substeps)"""
    kind, T, scale, payload, period_factor, substeps = job
    tr = CFG['trajectory']
    r = run_case(CFG, kind, np.radians(tr['start_deg']), np.radians(tr['end_deg']), T, scale,
                 payload, period_factor, substeps)[0]
    # 負載點：負載所在的位置，會受關節 4～6 的誤差影響
    r.metrics.update(zip(('load_rms', 'load_max', 'load_steady'),
                         r.point_metrics(CFG['experiments']['payload_position'])))
    return r


def all_jobs(durations, scales, payloads, base):
    jobs = set()
    for T in durations:
        for k in KINDS:
            # P0 不使用模型，所以各倍率的結果相同，只算一次
            jobs |= {(k, T, s, 0.0, 1, base) for s in (scales if k != 'P0' else [1.0])}
            jobs |= {(k, T, 1.0, p, 1, base) for p in payloads}
            jobs |= {(k, T, 1.0, 0.0, 0.5, base), (k, T, 1.0, 0.0, 1, 2 * base)}   # 收斂檢查
    return sorted(jobs, key=lambda j: j[4] * 1.0 / j[5])    # 較久的先跑


def main():
    tr, ex, base = CFG['trajectory'], CFG['experiments'], CFG['control']['substeps']
    Ts = [tr['duration'], tr['duration_fast']]
    scales, payloads = ex['model_scale'], ex['payload_mass']
    jobs = all_jobs(Ts, scales, payloads, base)
    workers = max(1, min(12, (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(workers) as pool:
        res = dict(zip(jobs, pool.map(run, jobs)))

    def get(kind, T, scale=1.0, payload=0.0, half=1, sub=base):
        return res[(kind, T, 1.0 if kind == 'P0' else scale, payload, half, sub)]

    def m(key, *a, **k):
        return get(*a, **k).metrics[key]

    # ================= 表 1 =================
    rows = []
    for T in Ts:
        cases = [('A 基準', 1.0, 0.0)] + [('B 參數誤差', s, 0.0) for s in scales] + \
                [('C 未知負載', 1.0, p) for p in payloads]
        for exp, s, p in cases:
            for k in KINDS:
                x = get(k, T, s, p).metrics
                rows.append([exp, T, s, p, k, x['tip_rms'], x['tip_max'], x['tip_steady'],
                             x['load_rms'], x['load_max'], x['load_steady']]
                            + [float(v) for key in ('joint_rms', 'joint_max', 'joint_steady', 'tau_max')
                               for v in x[key]])
    save_csv('table1_metrics.csv', ['實驗', '軌跡時間 (s)', '模型倍率', '負載 (kg)', '控制器',
                                    '腕心運動 RMS (mm)', '腕心運動最大 (mm)', '腕心穩態 (mm)',
                                    '負載點運動 RMS (mm)', '負載點運動最大 (mm)', '負載點穩態 (mm)']
             + ['關節%d %s' % (j, n) for n in ('運動 RMS (°)', '運動最大 (°)', '穩態 (°)', '最大力矩 (N·m)')
                for j in range(1, 7)], rows)

    # ================= 容忍度分析 =================
    rows = []
    for T in Ts:
        for s in scales:
            e = {k: m('tip_rms', k, T, s) for k in KINDS}
            rows.append([T, round((s - 1) * 100), e['P0'], e['P1'], e['P2'], e['P3'],
                         e['P0'] / e['P1'], e['P1'] / e['P2'],
                         '是' if e['P2'] < e['P1'] else '否', '是' if e['P1'] < e['P0'] else '否',
                         e['P1'] - m('tip_rms', 'P1', T), e['P2'] - m('tip_rms', 'P2', T)])
    save_csv('tolerance.csv', ['軌跡時間 (s)', '模型誤差 (%)', 'P0 (mm)', 'P1 (mm)', 'P2 (mm)', 'P3 (mm)',
                               'P0/P1', 'P1/P2', 'P2 優於 P1', 'P1 優於 P0',
                               'P1 比模型正確時增加 (mm)', 'P2 比模型正確時增加 (mm)'], rows)
    tol = rows

    # ================= 驗收 =================
    checks = []

    def check(name, ok, detail):
        checks.append((name, bool(ok), detail))
    for T in Ts:
        r = [m('tip_rms', k, T) for k in KINDS]
        check('A（%g 秒）運動誤差 P0 > P1 > P2' % T, r[0] > r[1] > r[2],
              'P0～P3 = ' + '、'.join('%.4g' % v for v in r) + ' mm')
        check('A（%g 秒）P2、P3 接近 0（< P1 的 1%%）' % T, max(r[2], r[3]) < 0.01 * r[1],
              'P2 %.4g、P3 %.4g mm' % (r[2], r[3]))
        r = [m('tip_steady', k, T) for k in KINDS]
        check('A（%g 秒）只有 P0 有穩態誤差（其餘 < P0 的 1%%）' % T, max(r[1:]) < 0.01 * r[0],
              'P0～P3 = ' + '、'.join('%.4g' % v for v in r) + ' mm')
    worst = [0.0, 0.0]
    for s, p in [(s, 0.0) for s in scales if s != 1.0] + [(1.0, p) for p in payloads if p]:
        for T in Ts:
            a, b = (m('tip_steady', k, T, s, p) for k in ('P1', 'P2'))
            worst[0] = max(worst[0], abs(a - b) / a)
        for k in KINDS:
            a, b = (m('tip_steady', k, T, s, p) for T in Ts)
            worst[1] = max(worst[1], abs(a - b) / a)
    check('B、C：P1 與 P2 穩態誤差相差 < 1%', worst[0] < 0.01, '最大相差 %.3g%%' % (100 * worst[0]))
    check('B、C：2 秒與 1 秒穩態誤差相差 < 1%', worst[1] < 0.01, '最大相差 %.3g%%' % (100 * worst[1]))
    for k in KINDS:
        for T in Ts:
            e0, eh, es = (m('tip_rms', k, T), m('tip_rms', k, T, half=0.5),
                          m('tip_rms', k, T, sub=2 * base))
            # P0、P1：減半後變化 < 1%。P2、P3 的誤差幾乎全來自「週期內力矩固定」，
            # 應隨週期成正比縮小（一階收斂），所以檢查減半後約為一半
            ok = abs(eh - e0) < 0.01 * e0 if k in ('P0', 'P1') else abs(eh / e0 - 0.5) < 0.05
            check('收斂 %s（%g 秒）' % (k, T), ok and abs(es - e0) < 1e-3 * e0,
                  '1 ms %.6g；控制週期減半 %.6g；只減半積分步長 %.6g mm' % (e0, eh, es))
    lim = PumaDynamics().max_torque
    peak = np.max([r.metrics['tau_max'] for r in res.values()], axis=0)
    lines = ['# 階段 6 驗收結果', '', '由 `scripts/control_experiments.py` 自動產生。', '',
             '| 項目 | 結果 | 數值 |', '|---|---|---|'] + \
            ['| %s | %s | %s |' % (n, '通過' if ok else '**未通過**', d) for n, ok, d in checks] + \
            ['', '## 最大力矩（所有實驗中的最大值）', '',
             '| 關節 | 模擬 (N·m) | 論文 Table 7 上限 (N·m) |', '|---|---|---|'] + \
            ['| %d | %.4g | %.4g |' % (j + 1, peak[j], lim[j]) for j in range(6)] + \
            ['', '第一版模擬沒有加力矩上限，此表只供對照。', '']
    with open(os.path.join(RESULTS, 'acceptance_stage6.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines[6:]))

    # ================= 圖 =================
    ct = CFG['control']
    common = ['軌跡：起點 %s°，終點 %s°，結束後停留 %g 秒' % (tr['start_deg'], tr['end_deg'], ct['hold']),
              '增益：Kp = %g·M_ii、Kv = %g·M_ii（P0～P2 相同）；P3 用 kp = %g、kv = %g' %
              (ct['Kp'], ct['Kv'], ct['Kp'], ct['Kv']),
              '控制週期 %g ms，RK4；含馬達等效慣性' % (1000 * ct['period']),
              '限制：控制器模型與手臂使用相同方程式結構，沒有摩擦、感測雜訊、馬達延遲與力矩上限，'
              '誤差會比真實手臂小']

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2), sharey=True)
    for ax, T in zip(axes, Ts):
        for k in KINDS:
            r = get(k, T)
            c, ls, _ = STYLE[k]
            ax.semilogy(r.t, np.maximum(r.tip_err_mm, 1e-5), color=c, ls=ls, label=NAMES[k])
        ax.axvline(T, color='#666666', lw=0.8)
        ax.annotate('軌跡結束', (T, 1), (-3, -2), xycoords=('data', 'axes fraction'),
                    textcoords='offset points', ha='right', va='top', fontsize=7.5)
        ax.set_title('%g 秒軌跡' % T, loc='left')
        ax.set_xlabel('時間 (s)')
        ax.set_ylim(1e-5, 1e3)
    axes[0].set_ylabel('腕心位置誤差 (mm，對數軸)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=4,
               columnspacing=1.2, handlelength=2.6)
    save_figure(fig, 'fig3_tracking_error', '圖 3：模型正確時四種控制器的腕心追蹤誤差',
                common + ['腕心指 {6} 原點，不受關節 4～6 的誤差影響；小於 1e-5 mm 的值畫在底線'],
                ['%g 秒：運動中 RMS 為 ' % T + '、'.join('%s %.3g mm' % (k, m('tip_rms', k, T))
                                                  for k in KINDS) for T in Ts]
                + ['%g 秒：穩態誤差為 ' % T + '、'.join('%s %.3g mm' % (k, m('tip_steady', k, T))
                                                 for k in KINDS) for T in Ts]
                + ['%g 秒：P2 的運動 RMS，控制週期 1 ms 為 %.3g mm、0.5 ms 為 %.3g mm（%.2f 倍）；'
                   '控制週期不變、只減半積分步長則為 %.3g mm。所以 P2 在模型正確時的殘差主要來自控制週期'
                   '（每個週期內力矩固定），不是模型誤差或積分誤差'
                   % (T, m('tip_rms', 'P2', T), m('tip_rms', 'P2', T, half=0.5),
                      m('tip_rms', 'P2', T, half=0.5) / m('tip_rms', 'P2', T),
                      m('tip_rms', 'P2', T, sub=2 * base)) for T in Ts])

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=True)
    pct = [100 * (s - 1) for s in scales]
    for ax, T in zip(axes, Ts):
        for k in KINDS[:3]:
            c, ls, mk = STYLE[k]
            ax.plot(pct, [m('tip_rms', k, T, s) for s in scales], color=c, ls=ls, marker=mk,
                    ms=5, clip_on=False, zorder=3, label=NAMES[k])
        ax.set_title('%g 秒軌跡' % T, loc='left')
        ax.set_xticks(pct, ['%+.0f' % p if round(p) else '0' for p in pct])
        ax.set_xlabel('控制器模型的誤差 (%)')
    # 兩圖共用縱軸，範圍要涵蓋兩圖全部的值
    axes[0].set_ylim(0, 1.08 * max(max(r[2:5]) for r in tol))
    axes[0].set_ylabel('腕心運動 RMS 誤差 (mm)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=3)
    save_figure(fig, 'fig4_model_error', '圖 4：模型誤差對腕心運動誤差的影響', common + [
        '控制器模型的質量與連桿慣性同乘 %s；質心、馬達慣性不變' % scales,
        'P0 不使用模型，所以是水平線；數值見 `tolerance.csv`'],
        ['%g 秒、誤差 %+d%%：P0 %.3g、P1 %.3g、P2 %.3g mm；P2 優於 P1：%s；P1 優於 P0：%s'
         % (r[0], r[1], r[2], r[3], r[4], r[8], r[9]) for r in tol])

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0))
    w = 0.21
    panels = [('腕心（{6} 原點）', '穩態誤差 (mm)', lambda x: x['tip_steady']),
              ('負載點', '穩態誤差 (mm)', lambda x: x['load_steady']),
              ('關節 5', '穩態誤差 (°)', lambda x: x['joint_steady'][4])]
    for ax, (title, ylabel, pick) in zip(axes, panels):
        for i, k in enumerate(KINDS):
            v = [pick(get(k, Ts[0], 1.0, p).metrics) for p in payloads]
            x = np.arange(len(payloads)) + (i - 1.5) * w
            ax.bar(x, v, w * 0.9, color=STYLE[k][0], hatch=['', '///', '...', 'xxx'][i],
                   edgecolor='white', linewidth=0, label=NAMES[k])
            for a, b in zip(x, v):
                ax.annotate('%.1f' % b if b >= 0.05 else '≈0', (a, b), (0, 2),
                            textcoords='offset points', ha='center', fontsize=5.3)
        ax.set_title(title, loc='left')
        ax.set_xticks(range(len(payloads)), ['%g' % p for p in payloads])
        ax.set_xlabel('未知負載質量 (kg)')
        ax.set_ylabel(ylabel)
        ax.margins(y=0.1)
        ax.grid(axis='x', visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=4,
               columnspacing=1.2)
    save_figure(fig, 'fig5_payload', '圖 5：未知負載對穩態誤差的影響', common + [
        '負載為點質量，位於 {6} 的 %s m；控制器不知道負載' % ex['payload_position'],
        '腕心（{6} 原點）不受關節 4～6 偏轉影響；負載點會，所以兩者分開畫，並附關節 5 的誤差',
        '圖中為 %g 秒軌跡；1 秒與 2 秒的穩態誤差幾乎相同（見 `acceptance_stage6.md`）' % Ts[0]],
        ['%g kg：%s%s ' % (p, where, name) + '、'.join('%s %.3g mm' % (k, m(key + tail, k, Ts[0], 1.0, p)) for k in KINDS)
         for p in payloads for key, where in (('tip', '腕心'), ('load', '負載點'))
         for tail, name in (('_rms', '運動 RMS'), ('_steady', '穩態誤差'))]
        + ['%g kg：關節 5 穩態誤差 ' % p + '、'.join(
            '%s %.3g°' % (k, get(k, Ts[0], 1.0, p).metrics['joint_steady'][4]) for k in KINDS)
           for p in payloads])
    print('\n'.join(','.join('%.4g' % v if isinstance(v, float) else str(v) for v in r) for r in tol))
    return all(ok for _, ok, _ in checks)


if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
