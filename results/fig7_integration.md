# 圖 7：整合後的 GUI 與 Gazebo

![](fig7_integration.png)

## 產生指令

```bash
tools/integration_check/run.sh
```

## 設定

- 起點 (0, −30, 30, 0, 45, 0)°；終點為練習題 ⁰₆T 的第 7 組 IK 解
- 控制器 P1，軌跡 3 秒，控制器模型誤差 +20%，末端負載 2 kg（控制器不知道）
- 左：教學 GUI 的「軌跡與控制」分頁；右：播放結束後的 Gazebo 場景相機影像
- Gazebo 只重現 Python 模擬算出的關節位置，不是由 Gazebo 自己計算力矩

## 圖中看到的事實

- 播放結束後驗證區 ①、② 都是「一致」
- 其餘數值見圖中表格與 `acceptance_stage7.md`

> 解讀請自行撰寫。
