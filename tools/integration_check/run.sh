#!/usr/bin/env bash
# 階段 7 整合驗收：用原本的 teaching.launch.py 啟動 Gazebo，自動操作教學 GUI 走完
#   手動輸入 ⁰₆T → 8 組 IK → 選一組 → 計算 → 播放 → 比對 Gazebo 末端位置
#
#   tools/integration_check/run.sh      # 約 1 分鐘；不會開啟視窗
#
# 輸出：results/acceptance_stage7.md、results/fig7_integration.png
# 使用獨立的 ROS_DOMAIN_ID 與 IGN_PARTITION，不影響其他正在執行的模擬。
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; WS="$(cd "$HERE/../.." && pwd)"
source /opt/ros/humble/setup.bash; source "$WS/install/setup.bash"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/puma560_check.XXXXXX")"
export ROS_DOMAIN_ID=87 IGN_PARTITION="puma560_check_$$" QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1
PIDS=()
start_bg() { local log="$1"; shift; setsid "$@" >"$WORK/$log" 2>&1 & PIDS+=("$!"); }
cleanup() {   # 只關閉本腳本啟動的 process group
  local rc=$?; set +e
  for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null; done
  for _ in $(seq 1 40); do
    alive=0; for p in "${PIDS[@]}"; do kill -0 -- "-$p" 2>/dev/null && alive=1; done
    [[ $alive = 0 ]] && break; sleep 0.25
  done
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null; done
  if [[ $rc -ne 0 ]]; then echo "失敗，記錄檔在 $WORK"; else rm -rf "$WORK"; fi
  exit $rc
}
trap cleanup EXIT; trap 'exit 130' INT TERM

python3 "$WS/tools/record_demo/make_demo_world.py" "$WS/src/puma560_gazebo/worlds/teaching.sdf" "$WORK/world.sdf"
# world 參數會接在 gz_args 後面，加上 -s 只跑伺服器、不開 Gazebo 視窗
start_bg launch.log ros2 launch puma560_gazebo teaching.launch.py world:="-s $WORK/world.sdf"
start_bg bridge.log ros2 run ros_gz_bridge parameter_bridge "/demo_cam@sensor_msgs/msg/Image[ignition.msgs.Image"
# launch 自己開啟的 GUI 出現後（控制器都已就緒）才開始
for _ in $(seq 1 60); do pgrep -g "${PIDS[0]}" -f teaching_gui/teaching_gui >/dev/null && ok=1 && break; sleep 1; done
[[ "${ok:-0}" = 1 ]] || { tail -30 "$WORK/launch.log"; echo "teaching.launch.py 的 GUI 沒有啟動"; exit 1; }
sleep 2
python3 "$HERE/driver.py" "$WS/results" --ros-args -p use_sim_time:=true
pgrep -g "${PIDS[0]}" -f teaching_gui/teaching_gui >/dev/null || { echo "launch 開啟的 GUI 已中止"; exit 1; }
if grep -n "Traceback" "$WORK/launch.log"; then exit 1; fi
