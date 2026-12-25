# -*- coding: utf-8 -*-
"""關閉 Gazebo 的工具：只關自己啟動的，換過 process group、不理會 SIGINT 的也要關掉。"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from puma560_teaching_gui.launch_utils import gazebo_descendants, stop_gazebo  # noqa: E402

SLEEP = 'import signal, time; signal.signal(signal.SIGINT, signal.%s); time.sleep(60)'
PARENT = """
import subprocess, sys, time
for how in ('SIG_DFL', 'SIG_IGN'):
    subprocess.Popen([sys.executable, '-c', sys.argv[1] %% how, 'ign gazebo server'], start_new_session=True)
subprocess.Popen([sys.executable, '-c', sys.argv[1] %% 'SIG_DFL', 'other program'])
time.sleep(60)
""".replace('%%', '%')


def test_stops_only_own_gazebo():
    other = subprocess.Popen([sys.executable, '-c', SLEEP % 'SIG_DFL', 'ign gazebo server'])
    parent = subprocess.Popen([sys.executable, '-c', PARENT, SLEEP])
    try:
        end = time.time() + 10
        while len(gazebo_descendants(parent.pid)) < 2 and time.time() < end:
            time.sleep(0.05)
        assert len(gazebo_descendants(parent.pid)) == 2
        time.sleep(0.5)                          # 等子程序設定好 SIGINT 的處理方式
        t = time.time()
        stop_gazebo(parent.pid, wait=1.0)
        assert 0.9 < time.time() - t < 3         # 不理會 SIGINT 的那個等到逾時才強制關閉
        time.sleep(0.2)
        assert gazebo_descendants(parent.pid) == []
        assert parent.poll() is None and other.poll() is None
    finally:
        kids = subprocess.run(['pgrep', '-P', str(parent.pid)], capture_output=True, text=True).stdout.split()
        subprocess.run(['kill', '-KILL', *kids], capture_output=True)
        for p in (parent, other):
            p.kill()
            p.wait()
