#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""階段 5：圖 1（力矩拆解）、圖 2（快慢比較）、圖 6（8 組 IK 解的重力力矩）。"""
from common import (AQUA, BLUE, INK, INK2, ORANGE, WIDTH, load_yaml, np, plt, save_csv,
                    save_figure)
from puma560_teaching_gui.dynamics.jacobian import jacobian
from puma560_teaching_gui.dynamics.model import PumaDynamics
from puma560_teaching_gui.dynamics.trajectory import QuinticTrajectory
from puma560_teaching_gui.puma560_kinematics import fit_to_limits

EXERCISE = [60, -30, 30, 40, 45, -20]
TERMS = ['慣性項', '速度項', '重力項', '總和']


def torque_terms(model, traj, n=401):
    """回傳 (t, terms)，terms 形狀 (4, n, 6)：慣性、速度、重力、總和。"""
    t = np.linspace(0, traj.T, n)
    out = np.empty((4, n, 6))
    for k, tk in enumerate(t):
        q, qd, qdd = traj(tk)
        out[0, k], out[1, k], out[2, k] = model.M(q) @ qdd, model.V(q, qd), model.G(q)
        out[3, k] = model.inverse(q, qd, qdd)
    assert np.abs(out[:3].sum(axis=0) - out[3]).max() < 1e-9
    return t, out


def main():
    cfg = load_yaml('simulation_params.yaml')['trajectory']
    model = PumaDynamics()
    q0, qf = np.radians(cfg['start_deg']), np.radians(cfg['end_deg'])
    durations = [cfg['duration'], cfg['duration_fast']]
    data = {T: torque_terms(model, QuinticTrajectory(q0, qf, T)) for T in durations}
    T0, T1 = durations

    rows = []
    for T in durations:
        for k, name in enumerate(TERMS):
            x = data[T][1][k]
            for j in range(6):
                rows.append([T, j + 1, name, float(np.abs(x[:, j]).max()),
                             float(np.sqrt(np.mean(x[:, j]**2)))])
    save_csv('torque_terms.csv', ['軌跡時間 (s)', '關節', '項目', '最大絕對值 (N·m)', 'RMS (N·m)'], rows)

    common = ['軌跡：五次多項式，起點 %s°，終點 %s°' % (cfg['start_deg'], cfg['end_deg']),
              '模型：Armstrong 1986 參數，含馬達等效慣性，忽略摩擦，g = 9.81 m/s²',
              '各子圖縱軸刻度不同；數值見 `torque_terms.csv`']

    # ---- 圖 1 ----
    t, x = data[T0]
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 6.4), sharex=True)
    styles = [(BLUE, '--'), (ORANGE, '-.'), (AQUA, ':'), (INK, '-')]
    for j, ax in enumerate(axes.flat):
        for k, (c, ls) in enumerate(styles):
            ax.plot(t, x[k, :, j], color=c, ls=ls, lw=2.0 if ls == ':' else 1.5, label=TERMS[k])
        ax.set_title('關節 %d' % (j + 1), loc='left')
        ax.set_ylabel('力矩 (N·m)')
    for ax in axes[-1]:
        ax.set_xlabel('時間 (s)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=4)
    peak = np.abs(x).max(axis=1)
    save_figure(fig, 'fig1_torque_breakdown', '圖 1：六個關節的力矩拆解（%g 秒軌跡）' % T0, common, [
        '關節 %d：最大絕對值為慣性 %.3g、速度 %.3g、重力 %.3g、總和 %.3g N·m'
        % (j + 1, *peak[:, j]) for j in range(6)])

    # ---- 圖 2 ----
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 6.4), sharex=True)
    for j, ax in enumerate(axes.flat):
        for T, c, ls in ((T0, BLUE, '-'), (T1, ORANGE, '--')):
            t, x = data[T]
            ax.plot(t / T, x[3, :, j], color=c, ls=ls, label='%g 秒' % T)
        ax.set_title('關節 %d' % (j + 1), loc='left')
        ax.set_ylabel('總力矩 (N·m)')
    for ax in axes[-1]:
        ax.set_xlabel('軌跡進度 t / T')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=2)
    p0, p1 = (np.abs(data[T][1]).max(axis=1) for T in durations)
    ratio = [float(np.max(p1[k][:3] / p0[k][:3])) for k in range(3)]
    save_figure(fig, 'fig2_fast_vs_slow', '圖 2：%g 秒與 %g 秒軌跡的總力矩' % (T0, T1), common + [
        '橫軸為軌跡進度，兩條軌跡在同一橫軸位置的姿態相同'], [
        '關節 %d：總力矩最大絕對值由 %.3g 變為 %.3g N·m' % (j + 1, p0[3, j], p1[3, j])
        for j in range(6)] + [
        '時間減半時，慣性項變為 %.2f 倍、速度項 %.2f 倍、重力項 %.2f 倍' % tuple(ratio)])

    # ---- 圖 6：同一個 ⁰₆T 的 8 組解 ----
    lim = load_yaml('joint_limits.yaml')['real']
    lim = [tuple(np.radians(lim['joint_%d' % i])) for i in range(1, 7)]
    sols = model.robot.ik(model.robot.fk(np.radians(EXERCISE))).solutions
    G = np.array([model.G(s.q) for s in sols])
    det = [abs(float(np.linalg.det(jacobian(s.q, model.robot)))) for s in sols]
    ok = [fit_to_limits(s.q, lim) is not None for s in sols]
    save_csv('ik_gravity.csv', ['解'] + ['θ%d (°)' % i for i in range(1, 7)]
             + ['G%d (N·m)' % i for i in range(1, 7)] + ['|det J|', 'real 範圍內'],
             [[k + 1] + [float(v) for v in np.degrees(s.q)] + [float(v) for v in G[k]]
              + [det[k], '是' if ok[k] else '否'] for k, s in enumerate(sols)])

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharex=True)
    pos = np.arange(8)
    for ax, j, c in zip(axes, (1, 2), (BLUE, ORANGE)):
        bars = ax.bar(pos, G[:, j], width=0.55, color=c)
        for b, good in zip(bars, ok):
            if not good:                      # 超出範圍：改成空心斜線，黑白也能分辨
                b.set(facecolor='white', edgecolor=c, hatch='////', linewidth=1)
        ax.axhline(0, color=INK2, lw=0.8)
        for k in pos:
            v = G[k, j]
            ax.annotate('%.1f' % v if abs(v) >= 1 else '%.2f' % v, (k, v),
                        (0, 3 if v >= 0 else -3), textcoords='offset points', ha='center',
                        va='bottom' if v >= 0 else 'top', fontsize=7.5)
        ax.margins(y=0.18)
        ax.set_ylabel('關節 %d 重力力矩 (N·m)' % (j + 1))
        ax.grid(axis='x', visible=False)
    axes[1].set_xticks(pos, ['解 %d\n(%.0f, %.0f)' % (k + 1, *np.degrees(s.q[1:3]))
                             for k, s in enumerate(sols)])
    axes[1].set_xlabel('IK 解編號；括號內為 (θ2, θ3)，單位度')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=INK2, label='在 real 關節範圍內'),
                        Patch(fc='white', ec=INK2, hatch='////', label='超出 real 關節範圍')],
               loc='outside upper center', ncol=2)
    a2, a3 = np.abs(G[:, 1]), np.abs(G[:, 2])
    save_figure(fig, 'fig6_ik_gravity', '圖 6：同一個末端位姿的 8 組 IK 解，重力力矩不同', [
        '目標 ⁰₆T：姿態 %s° 的正向運動學' % EXERCISE,
        '靜止、無負載；完整數值見 `ik_gravity.csv`',
        'real 關節範圍僅供參考，未對照原廠手冊查證'], [
        '|G2| 介於 %.3g（解 %d）到 %.3g N·m（解 %d）'
        % (a2.min(), a2.argmin() + 1, a2.max(), a2.argmax() + 1),
        '|G3| 介於 %.3g 到 %.3g N·m' % (a3.min(), a3.max()),
        '在 real 範圍內的解：' + '、'.join(str(k + 1) for k in range(8) if ok[k]),
        '|det J| 介於 %.4f 到 %.4f' % (min(det), max(det))])


if __name__ == '__main__':
    main()
