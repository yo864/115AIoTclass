# MATLAB 相機定位：PnP + RANSAC

## 實驗目的
使用已知 3D 地標與 2D 像素對應，估計相機的位置與姿態，並評估誤匹配下的定位表現。

## 方法
- 150 個模擬地標、30 幀 S 型軌跡、640×480 影像、焦距 600 px。
- 加入標準差 1 px 的高斯雜訊及約 30% 隨機誤匹配。
- 使用 PnP 與 RANSAC（重投影門檻 3 px）估計相機位置，與真值比較。
- 相機中心 C = -Rᵀt（採列向量外參定義）。

## MATLAB 操作
需 MATLAB 與 Computer Vision Toolbox（支援 estimateWorldCameraPose、exportgraphics 的版本）。將目前工作資料夾設為本目錄，執行 camera_localization.m，會產生 MATLAB 軌跡圖、誤差圖與 CSV。

## 獨立模擬驗證
本環境沒有 MATLAB，因此使用 Python/OpenCV 另行執行相同實驗設計，並附上程式、實際輸出圖與 CSV。兩者亂數序列與 PnP 實作不同，數字不必完全一致。

| 指標 | Python 實測 |
|---|---:|
| 成功定位 | 30/30 |
| 平均位置誤差 | 0.0280 m |
| 位置 RMSE | 0.0304 m |
| 平均內點比例 | 66.54% |
| 平均內點重投影 RMSE | 1.316 px |

結果顯示，在本模擬條件下，RANSAC 能有效抑制誤匹配並恢復接近真值的軌跡。此結果不代表真實道路定位表現，也不是 MATLAB 實際輸出。

Python 重現：安裝 numpy、opencv-python、matplotlib，執行 verify_simulation.py。
