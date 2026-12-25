# 階段 0：基準紀錄

- 日期：2026-12-25
- 分支：`feature/dynamics`，從 `main` 的 `3b1d19d` 建立
- 用途：之後每個階段都要重跑同一組測試，確認既有的 FK、IK、URDF 行為沒有改變

## 1. 原有測試

```bash
cd ~/puma560_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
python3 -m pytest src/puma560_teaching_gui/test src/puma560_description/test -v -p no:anyio
```

結果：**24 / 24 通過**，沒有略過。

| 測試檔 | 通過／總數 | 內容 |
|---|---|---|
| `test_ik.py` | 10 / 10 | 8 組解、手腕翻轉、奇異、無解、關節範圍、手動輸入矩陣 |
| `test_kinematics.py` | 10 / 10 | DH 表、FK 已知姿態、旋轉矩陣性質、分組乘法、TCP |
| `test_urdf_matches_dh.py` | 4 / 4 | 展開後的 URDF 與 DH 比對（`default`、`real` 各 2 項） |

pytest 只回報通過與否。下表的最大誤差是用相同的亂數種子和姿態另外計算的：

| 項目 | 樣本 | 最大矩陣元素誤差 | 測試容許值 |
|---|---|---|---|
| IK 解代回 FK | 1000 組姿態 × 8 組解 | 7.9e-15 | 1e-6 |
| URDF 與 DH（{1}～{6}） | 202 組姿態，`default` 與 `real` | 4.4e-16 | 1e-9 |

矩陣的位置部分以 m 計，旋轉部分無單位。

這些測試不啟動 Gazebo 或 GUI。GUI 沒有自動測試，階段 7 需要手動逐項確認。

## 2. 環境

| 項目 | 版本 |
|---|---|
| Python | 3.10.12 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| SymPy / matplotlib | 1.14.0 / 3.10.9 |
| pytest | 6.2.5 |
| Gazebo Fortress | 6.18.0 |
| 中文字型 | Noto Sans CJK |

階段 0 沒有安裝任何套件。

## 3. 既有截圖的用途

檔案都在 `docs/images/`。

| 檔案 | 畫面內容 | 適合說明 | 注意事項 |
|---|---|---|---|
| `gui_fk.png` | 練習題姿態 (60, −30, 30, 40, 45, −20)°、⁰₆T、DH 表、兩行驗證皆為「一致」 | FK 已完成，且 Gazebo 與 DH 公式一致 | 最適合當「既有成果」主圖 |
| `gui_ik.png` | 同一姿態的 8 組 IK 解 | IK 已完成；同一末端位姿有多種構型 | **舊版畫面**，沒有後來新增的「手動輸入 ⁰₆T」按鈕 |
| `gui_singular.png` | θ5 = 0 的紅色奇異提示 | 目前只會提示手腕奇異，可帶出為何需要 Jacobian | 尚未涵蓋手肘、肩部奇異 |
| `gazebo_exercise.png` | 練習題姿態的 Gazebo 手臂（第 1 組解） | 模擬環境與手臂外觀 | 外觀為示意，不是原廠 CAD |
| `gazebo_ik_solution7.png` | 同一 ⁰₆T 的第 7 組解 | 與上一張並排，帶出「構型不同，重力力矩是否相同」 | 重力關閉，圖中沒有力矩資訊 |
| `demo.gif` | 拉桿、奇異提示、TCP、IK 套用的操作過程 | 口頭報告或 GitHub 展示 | 動畫不適合放在紙本計畫書 |

## 4. 系統流程圖

![系統流程圖](system_flow.png)

- 灰藍底、實線框：已完成
- 白底、虛線框：本次新增（階段 0 時尚未實作）
- 原始檔：`system_flow.dot`

重新產生：

```bash
dot -Tpng -Gdpi=300 docs/dynamics/system_flow.dot -o docs/dynamics/system_flow.png
```
