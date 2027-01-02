# v1.0 Pipeline 設定檔（version 1）

> 目前只完成**設定檔的讀取與驗證**。Pipeline 引擎、`adore-doe` 命令列與報告尚未實作（依 `SPEC_v0.4_v1.0.md` 第 6 節分步進行）。

```python
from adore_doe.pipeline import load_config
cfg = load_config("examples/configs/ic_demo.yaml")     # 需要 pip install "adore-doe[pipeline]"
```

## 規則
* **所有錯誤一次列出**，每一項都標明欄位路徑（例如 `active_learning.stopping.n_max: ...`）。
* **未知的鍵是錯誤**（避免拼錯後被忽略），並提示最接近的名稱；**重複的 YAML 鍵是錯誤**。
* 只使用安全的 YAML 載入（不執行任何物件標籤）。驗證時**不會匯入或執行**你的模擬器。
* 預設值 = 現有函式庫函式的預設值（有測試鎖定）。
* 相對路徑以**設定檔所在資料夾**為基準。
* YAML 小陷阱：`1e-6` 會被 YAML 當成文字（這裡仍接受數字寫法）；名稱 `yes/no/on/off` 要加引號。

## 欄位（粗體為必填）
| 區段 | 欄位（預設） |
|---|---|
| **version** | 只能是 `1` |
| **project** | **name**（字母、數字、`_`、`-`）、seed（不填則執行時產生並記錄）、data_origin（`synthetic`／`simulation`／`experiment`／`unspecified`，預設 unspecified）、output_dir（`runs`） |
| **factors** | 清單：**name, low, high**, unit。只支援數值因子 |
| **responses** | 清單：**name**, unit |
| design | type（`i_optimal`／`ccd`／`csv`，預設 `i_optimal`）、runs（i_optimal 必填且 ≥ 模型項數）、model（同 modeling.model）、center_points（1，CCD 用）、path（csv 用）、n_starts（20）、allow_replicates（false） |
| data | results_csv（選填） |
| simulation | mode（`manual`／`callable`）、callable（`module:function`） |
| active_learning | enabled（true）、strategy（`ivr`／`i_optimal`／`max_variance`／`random`）、batch_size（1）、**stopping.n_max**（啟用時必填）、stopping：response_min_r2（0.95，可逐響應）、aggregate_r2、aggregate_method（`mean`／`weighted_mean`）、weights、consecutive（3）、n_min（k(k−1)/2）；進階：n_candidates（500）、n_integration（512）、min_distance（0）、n_restarts（3）、reestimate_hyperparameters（true）、cv_splits（5） |
| modeling | model（`quadratic`）、selection（method／criterion／alpha_in／alpha_out／hierarchy）、validation：min_r2_pred（0.80）、max_lof_alpha（0.05；`null` = 不檢查）、min_df_resid（1） |
| residual_correction | **enabled（預設 false）**、learners（gp, mlp, svr）、min_gain（0.05）、lam（`auto` 或 0–1） |
| optimization | 有此區段即啟用；inputs：`{fixed: v}`／`{range: [lo, hi]}`／目標；goals（每個響應恰好一種）：`{maximize: true 或 {low, target}}`、`{minimize: ...}`、`{target: v, tol: t}`、`{min: a, max: b}`，可加 weight、shape；method（`slsqp`／`ga`）、pareto（false）、surrogate（`rsm`／`hybrid`，預設 rsm）、n_starts（20）、pop_size（80）、generations（120） |
| sensitivity | 有此區段即啟用；sigma（至少一個 > 0）、specs（`{min,max}` 或 `{target,tol}`）、setting（`optimum`／`center`／各因子值）、before（`center`／各因子值）、n（10000）、include_residual（false）、coef_dist（`normal`／`t`）、truncate（true）、tornado（true）、sobol（true） |
| report | formats（`[html, xlsx]`）、language（`en`／`zh-TW`）、hide_sections。**`status`、`warnings`、`validation`、`limitations` 不可隱藏** |

## 目前不支援（會明確報錯，不會默默忽略）
線性約束 `constraints`（最佳化器無法強制執行）、類別因子、PDF 輸出（用瀏覽器由 HTML 另存）、Excel 輸入。
