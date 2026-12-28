# v1.0 Pipeline：執行目錄、狀態與資料交換

> 第 2 步提供的是**基礎元件**。Pipeline 引擎與 `adore-doe` 命令列尚未實作，所以目前不能端到端執行或續跑。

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
