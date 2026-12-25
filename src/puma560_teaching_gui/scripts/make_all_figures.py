#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一個指令重新產生圖 1～6、所有 CSV 與階段 6 驗收表。"""
import control_experiments
import torque_figures

if __name__ == '__main__':
    torque_figures.main()
    raise SystemExit(0 if control_experiments.main() else 1)
