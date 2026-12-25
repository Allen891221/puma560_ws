# 推導筆記 3：Gazebo 重力補償驗證（階段 8）

目的：用獨立的物理引擎檢查 Python 的 G(Θ)。只做靜態支撐，沒有驗證 M 和 V。

## 1. 做法

1. **靜態檢查**（不開 Gazebo）：由 URDF 的質量、質心計算位能 U，以 ∂U/∂θ 的中央差分和 Python 的 G(Θ) 比較。見 `src/puma560_description/test/test_urdf_dynamics.py`。
2. **模擬**：重力 (0, 0, −9.81)，關節只接受力矩命令，τ = s·G(Θ)，s = 0、0.8、1。

## 2. 怎麼避免補償開始前手臂先掉下來

力矩控制器啟動、補償節點連上之前，關節沒有力矩，手臂會先下垂。所以節點分成兩段：

| 階段 | 力矩 | 回授 |
|---|---|---|
| 放開前（準備，不列入結果） | 計算力矩控制，把手臂帶回起始姿態，直到各軸誤差連續 0.3 秒小於 0.01° | 有 |
| 放開後（t = 0 起，圖 8 的資料） | τ = s·G(Θ) | **沒有** |

兩段使用同一個力矩控制器，切換時力矩不中斷。放開後沒有位置、速度回授，也沒有調高阻尼。

試過但不採用：另外用位置控制器定住手臂再切換。同時宣告 position 與 effort 介面時，實測手臂沒有被定住。

## 3. 限制

- `/joint_states` 的順序不是 joint_1～6，節點依名稱對應。
- URDF 的 damping = 0.5 與速度上限 3.0 rad/s 會改變下垂的快慢，不影響靜止時的力矩平衡。
- 有兩處非文獻值，見 [02_parameters.md 第 8 節](02_parameters.md)。
- Gazebo 模型沒有馬達等效慣性，也沒有碰撞外形。

## 4. 重現

```bash
python3 tools/gravity_check/run.py
```

結果見 `results/fig8_gravity_compensation.md` 與 `results/acceptance_stage8.md`。
