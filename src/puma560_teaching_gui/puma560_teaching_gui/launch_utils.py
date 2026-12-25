# -*- coding: utf-8 -*-
"""launch 檔與 GUI 共用：把自己啟動的 Gazebo 確實關掉。

ros_gz_sim 透過 shell 啟動 Gazebo。launch 自己關閉時只會通知那個 shell，Gazebo 本體會留在背景
（在 Terminal 按 Ctrl+C 則整組程序都會收到，沒有這個問題）。
"""
import os
import signal
import subprocess
import time


def gazebo_descendants(root):
    """root 的子孫程序中屬於 Gazebo 的 PID；不會包含其他 launch 啟動的 Gazebo。"""
    children, names = {}, {}
    out = subprocess.run(['ps', '-eo', 'pid=,ppid=,stat=,args='], capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, ppid, stat, args = line.split(None, 3)
        if not stat.startswith('Z'):
            children.setdefault(int(ppid), []).append(int(pid))
            names[int(pid)] = args
    found, todo = [], [root]
    while todo:
        for pid in children.get(todo.pop(), []):
            todo.append(pid)
            if 'ign gazebo' in names[pid]:
                found.append(pid)
    return found


def _send(pids, sig):
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def kill_gazebo(pids):
    """強制關閉 pids 中仍是 Gazebo 的程序（先看指令內容，避免 PID 已被其他程式使用）。"""
    for pid in pids:
        try:
            with open('/proc/%d/cmdline' % pid, 'rb') as f:
                if b'ign gazebo' in f.read().replace(b'\0', b' '):
                    _send([pid], signal.SIGKILL)
        except FileNotFoundError:
            pass


def stop_gazebo(root=None, wait=4.0):
    """先送 SIGINT 讓 Gazebo 正常結束，逾時才強制關閉。"""
    pids = gazebo_descendants(root or os.getpid())
    _send(pids, signal.SIGINT)
    end = time.monotonic() + wait
    while pids and time.monotonic() < end:
        time.sleep(0.1)
        alive = gazebo_descendants(root or os.getpid())
        pids = [p for p in pids if p in alive]
    kill_gazebo(pids)


def shutdown_all(reason):
    """給 Node(on_exit=...) 使用。"""
    from launch.actions import OpaqueFunction, Shutdown

    def _stop(_context):
        stop_gazebo()
    return [OpaqueFunction(function=_stop), Shutdown(reason=reason)]
