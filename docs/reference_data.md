# 參考資料（全部是 SYNTHETIC，非真實 IC 資料）

沒有實驗資料時，可用以下三種方式試跑並核對答案。

**真實函數**（`examples/configs/synthetic_sim.py`）：`a=(Width−30)/10, b=(Spacing−17.5)/7.5, c=(Thickness−50)/20`
* Capacitance = 1.30 + 0.35a − 0.30b + 0.15c + 0.10ab − 0.06b²
* Resistance = 55 − 12a − 8c + 3a² + 2.5c² − 2ac
* Delay = 71.5 + 6a − 10b − 12c + 4ab + 3c²　（另加 0.5 % 雜訊）

**最佳化設定**：Thickness 固定 50；Capacitance 1.30 ± 0.15；Resistance 最小；Delay ≤ 75。

| 用法 | 指令 |
|---|---|
| A. 用現成 17 筆資料，直接出報告 | `adore-doe run examples/configs/ic_from_data.yaml` |
| B. 自動 Active Learning | `adore-doe run examples/configs/ic_auto.yaml` |
| C. 手動模式（模擬真實使用） | `adore-doe run examples/configs/ic_demo.yaml`，之後重複：`python examples/fill_results.py <執行目錄>` → `adore-doe resume <執行目錄>` |

## 參考答案

| | Width | Spacing | Capacitance | Resistance | Delay |
|---|---|---|---|---|---|
| 真實函數的最佳解（網格搜尋） | 38.0 | 25.0 | 1.30 | 47.32 | 69.5 |
| A（我的環境） | 38.21 | 25.0 | 1.300（預測） | 47.05 | 69.85 |
| B（我的環境，14 runs） | 38.15 | 25.0 | 1.300 | 47.12 | 69.62 |

Width 在 ±1、Resistance 在 ±1 內屬正常差異（雜訊與套件版本）。C 的流程與 B 相同。

## 自己做資料時注意
確定性模擬器的重複點結果完全相同（純誤差 0），會使 Lack-of-Fit 把任何微小偏差判為顯著而中止。避免重複點（CCD 用 `center_points: 1`），或設 `modeling.validation.max_lof_alpha: null`。
