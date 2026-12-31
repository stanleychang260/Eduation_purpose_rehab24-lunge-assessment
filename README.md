# REHAB24-6 弓箭步動作品質評估

使用 3D 動作捕捉骨架辨識弓箭步動作是否正確。每輪用 7 人訓練、1 人測試，合併 8 輪共 174 筆預測。這是公開資料的分類實驗，未驗證術後患者的臨床適用性。

## 結果

| 模型 | 準確率 | Macro F1 |
|---|---:|---:|
| SVM | 71.3% | 0.706 |
| XGBoost | 69.0% | 0.681 |
| RF-RFE | 67.8% | 0.668 |
| KNN | 65.5% | 0.654 |
| Random Forest | 63.8% | 0.629 |

完整特徵 SVM 找出 96 次錯誤中的 75 次，漏判 21 次，另有 29 次誤報。各受試者準確率介於 38.1% 和 100%。只用前膝角速度的探索分析同樣判對 124 次，但有 52 筆預測不同。

![SVM 跨受試者測試](results/fold.png)

[模型指標](results/metrics.csv) · [逐人結果](results/folds.csv) · [逐次預測](results/predictions.csv) · [混淆矩陣](results/matrix.png) · [角度曲線](results/curve.png)

## 重現實驗

使用 Python 3.12。Windows PowerShell 在專案根目錄執行以下指令。首次下載約 551 MB，只抓取 3D 骨架與標註。繪圖使用微軟正黑體。

    py -3.12 -m venv .venv
    .venv/Scripts/python.exe -m pip install -r requirements.txt
    .venv/Scripts/python.exe download.py
    .venv/Scripts/python.exe experiment.py
    .venv/Scripts/python.exe plots.py

## 來源與使用範圍

Černek et al. (2024), [REHAB24-6 v1](https://doi.org/10.5281/zenodo.13305826)，採 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 授權。特徵表、圖表和預測由原始資料篩選、轉換與分析而成，使用衍生資料請遵守原授權。儲存庫未收錄影片或原始骨架。checksums.csv 列出完整資料集的官方 MD5。
