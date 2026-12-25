# -*- coding: utf-8 -*-
"""圖表腳本共用：路徑、樣式、存檔。"""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402,F401
import yaml  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
# 圖表一律使用原始碼目錄的程式與設定，避免用到尚未重新 build 的舊版
sys.path.insert(0, os.path.join(HERE, '..'))
os.environ['PUMA560_CONFIG_DIR'] = os.path.join(ROOT, 'src', 'puma560_description', 'config')
os.environ['PUMA560_DH_YAML'] = os.path.join(os.environ['PUMA560_CONFIG_DIR'], 'dh_params.yaml')
RESULTS = os.path.join(ROOT, 'results')

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
WIDTH = 6.3   # 吋；A4 直式扣除邊界

plt.rcParams.update({
    'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'], 'font.size': 8.5,
    'axes.unicode_minus': False, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.frameon': False, 'lines.linewidth': 1.5, 'figure.constrained_layout.use': True,
})


def load_yaml(name):
    with open(os.path.join(os.environ['PUMA560_CONFIG_DIR'], name), encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_figure(fig, name, title, settings, facts,
                command='python3 src/puma560_teaching_gui/scripts/make_all_figures.py'):
    """存成 300 dpi PNG，並寫一份同名 .md 說明（指令、設定、圖中事實）。"""
    os.makedirs(RESULTS, exist_ok=True)
    fig.savefig(os.path.join(RESULTS, name + '.png'), dpi=300, facecolor='white')
    plt.close(fig)
    lines = ['# ' + title, '', '![](%s.png)' % name, '', '## 產生指令', '', '```bash',
             command, '```', '',
             '## 設定', ''] + ['- ' + s for s in settings] + \
            ['', '## 圖中看到的事實', ''] + ['- ' + s for s in facts] + \
            ['', '> 數字由程式依本次計算結果自動填入；解讀請自行撰寫。', '']
    with open(os.path.join(RESULTS, name + '.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('已存', name)


def _fmt(v):
    if isinstance(v, float):
        return '0' if abs(v) < 1e-12 else '%.6g' % v     # 捨入雜訊（約 1e-15）寫成 0
    return v


def save_csv(name, header, rows):
    os.makedirs(RESULTS, exist_ok=True)
    # utf-8-sig：Excel 直接開啟時中文不會亂碼
    with open(os.path.join(RESULTS, name), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[_fmt(v) for v in r] for r in rows])
    print('已存', name)
