# v1.0 Pipeline：執行目錄、狀態與資料交換

> 引擎（`run_pipeline` / `resume_pipeline`）已可端到端執行。`adore-doe` 命令列與 HTML 與 Excel 報告皆已可用。

## 執行目錄
`<output_dir>/<project>/<run_id>/`（相對於設定檔所在資料夾）
```
config.snapshot.yaml   設定檔快照（含預設值）；建立後不可修改
environment.json       Python、平台、套件版本
state.json             狀態、階段、輪次、seed、警告、資料檔雜湊、歷程
log.txt
data/  rounds/round_001/  results/  report/
```

## 狀態
`created → running ⇄ waiting_for_results`；`running → completed / stopped / failed`。
`failed` 修正原因後可續跑；`stopped`（例如驗證閘門失敗）與 `completed` 不可續跑。`stopped`、`failed` 一定要有原因。寫入採「暫存檔 + 改名」。

## 可重現與完整性
* seed：設定檔沒給時產生一次並記錄，續跑沿用。
* 開啟執行目錄時：設定快照被改過 → 拒絕；套件或 Python 版本不同 → 記一筆 `environment_changed` 警告。
* 所有警告寫入 `state.json`（相同者累加次數），區塊中途出錯也會記錄，並照常顯示。
* Pipeline 寫出的資料檔記 SHA-256，可用 `changed_files()` 找出被改或遺失者。

## 你要填的檔案
每輪有 `proposed.csv`（原始建議值，不要改）與 `next_runs.csv`（把響應欄填上）。
* 欄位：`StdOrder, RunOrder, PointType, Source, Stage, 因子…, 響應…`（`ExperimentDataset` 格式，不含中繼資料行，UTF-8 BOM）。
* 可以重新排序（以 `StdOrder` 對應）；**不可**增刪列或改因子值。
* 缺值、非數字、超出範圍一律報錯並指出列與欄，**不自動補值**。已填過結果的檔案不會被覆蓋。
* Excel 存檔請選「CSV UTF-8（逗號分隔）」。

## 引擎

```python
from adore_doe.pipeline import run_pipeline, resume_pipeline, pending_runs_file

run = run_pipeline("examples/configs/ic_demo.yaml")          # manual 模式：寫出 next_runs.csv 後暫停
print(run.status, pending_runs_file(run))                     # 填好響應欄後：
run = resume_pipeline(run.path)                               # 重複到 status == "completed" 或 "stopped"
```
自動模式：`run_pipeline(cfg, simulator=函式)`，或在設定檔用 `simulation: {mode: callable, callable: "模組:函式"}`。函式收到實際單位的因子 `DataFrame`，回傳含每個響應的 `DataFrame` 或 dict。示範：`python examples/run_pipeline_demo.py`（**Synthetic**）。

| 階段 | 做什麼 | `results/` 的輸出 |
|---|---|---|
| design | 產生初始設計（或讀 `data.results_csv`，此時不產生設計） | `data/round_000.csv` |
| active_learning | 停止規則、逐輪建議 | `al_history.csv`、`al_stop.json` |
| modeling | RSM、轉換診斷、驗證閘門 | `coefficients_*`、`anova_*`、`fit_statistics.json`、`equations.json`、`transform_recommendations.json`、`validation.csv` |
| residual_correction | 混合模型（啟用時） | `residual_*.csv`、`residual_summary.json` |
| optimization | 單一折衷解（選用 Pareto） | `optimization.csv/.json`、`pareto.csv` |
| sensitivity | 前後蒙地卡羅、變異分解、Tornado、Sobol | `monte_carlo.csv`、`uncertainty_decomposition.csv`、`sensitivity.json`、`tornado.csv`、`sobol.csv` |
| 結束 | | `summary.json` |

**行為**
* 驗證閘門失敗 → `stopped`（`validation_failed`），保留 `validation.csv`，不自動改用別的模型、不可續跑。
* `budget_exhausted` → 記警告「目標未達成」，仍用已收集的資料繼續分析。
* 結果不完整時 `resume_pipeline` 丟出 `DataError`，執行狀態維持 `waiting_for_results`。
* 模擬器出錯 → `failed`，修正後可 `resume`，已完成的資料會沿用。
* **續跑是重放**：從存下的資料逐輪重新擬合，結果與不中斷執行相同（有測試），但耗時隨輪數增加；重放時相同警告的 `count` 會累加。

**限制**
* 混合模型（`surrogate: hybrid`）只有其 RSM 部分通過驗證閘門；ML 修正沒有校準的不確定性，也沒有用獨立驗證資料檢查。
* 引擎沒有接收獨立驗證資料的欄位。
* 結果的一致性只在相同套件版本下驗證。


## 命令列

```bash
adore-doe validate config.yaml
adore-doe run config.yaml            # 完成或中止時自動寫出報告（--no-report 可關閉）
adore-doe resume <執行目錄>
adore-doe report <執行目錄> --language zh-TW
adore-doe version
```
也可用 `python -m adore_doe ...`。結束代碼：0 完成、1 錯誤、3 等待結果、4 中止（例如驗證閘門失敗）。

## HTML 報告

`<執行目錄>/report/report.html`，單一檔案、圖表內嵌；需要 PDF 時用瀏覽器列印另存。
* `status`、`warnings`、`validation`、`limitations` 一定顯示；其他章節可用 `report.hide_sections` 隱藏。
* 資料來源依 `project.data_origin`（`synthetic` / `simulation` / `experiment` / `unspecified`）標示。
* 未安裝 matplotlib 時圖表省略並寫明原因。
* 圖表以儲存的資料重新擬合 RSM 繪製；zh-TW 報告的函式庫訊息附中文摘要並保留原文（部分原文本身是中文）。

參考資料見 [`reference_data.md`](reference_data.md)。

## Excel 報告

`<執行目錄>/report/report.xlsx`（需 `pip install "adore-doe[report]"`）。命令列依 `report.formats` 產生 HTML 與／或 Excel。
* 與 HTML 使用同一批儲存結果；`status`、`warnings`、`limitations`、`validation` 工作表一定存在。**只有表格，沒有圖**（圖在 HTML）。
* 數值保持數值；文字一律存成文字，以 `=` 開頭的名稱不會變成公式。
* 檔案若正開在 Excel 中會寫入失敗並提示關閉後重跑 `adore-doe report`。

