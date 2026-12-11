# Phase 7：最佳化

範圍：驗證閘門、輸入角色與響應目標、composite desirability（單一折衷解，預設）、SLSQP 多起點與 GA（自行實作）、NSGA-II（Pareto 前緣，進階，自行實作）、外插警告、不可行回報、pymoo adapter（選用）。

## 1. 一個核心規則：最佳化器只使用「通過驗證的 RSM surrogate」

`OptimizationProblem` 只接受 `ValidatedSurrogate`——由已擬合的 RSM（或混合）模型加上**明確的驗證檢查**構成。**資料集與原始 DOE 資料會被拒絕**（有測試，並有 AST 檢查確認最佳化模組沒有匯入資料集類別）。
驗證檢查（`ValidationCriteria`；以下預設值是我的提議，可調整）：

| 檢查 | 預設 | 說明 |
|---|---|---|
| 殘差自由度 | ≥ 1 | 沒有殘差 df 就沒有任何不確定性陳述 |
| 預測 R²（PRESS） | ≥ 0.80 | 不可定義（槓桿值 1）視為不通過 |
| Lack-of-Fit | p ≥ 0.05 | 有重複點時才能檢定；**沒有重複點時標示「不可用、未驗證」但不阻擋**（ADR-010：預設只有 1 個中心點） |

不通過時預設拋出 `SurrogateValidationError`（`on_fail="warn"` 才改為警告）。**不要為了通過而調整門檻**；該做的是補實驗、改模型或使用混合模型。
實例：`ic_like`（比值型、非多項式）的預測 R² 為 0.88–0.998，但 Lack-of-Fit p 為 0.002 / 0.038 / 0.025，閘門正確地拒絕了它。

## 2. 問題規格

**輸入（實際單位）**：未提及＝`Free()`（最佳化器在範圍內自由選擇，你的決定 (a)）；`Fixed(值)`（不再是決策變數）；`Range(low, high)`（子範圍，可加 `goal=`）；或直接給目標 `Maximize()/Minimize()/Target()/Bounds()`（對輸入值本身）。
**響應**：`Maximize(low, target)`、`Minimize(target, high)`、`Target(value, tol)`、`Bounds(low, high)`（硬性限制）；沒有目標的響應被忽略。
* 「**特定值**」是**目標帶**（`value ± tol`），不是等式：`d = 1` 在 value，線性（或以 `shape` 調整）降到帶的邊界為 0。
* `low/target/high` 留 None 時，由模型在設計區域上的預測範圍自動補上（「最大值/最小值」＝該範圍的最好端）。
* `weight`＝重要性；`shape`＝Derringer–Suich 的 s、t。

**Composite desirability**：`D = (Π dᵢ^wᵢ)^(1/Σwᵢ)`，只要有一個 `dᵢ = 0` 則 `D = 0`（Bounds 不貢獻 `d`，只作為限制）。
**求解的目標函數**：`f(u) = −D(u) + 10 × violation(u)`，其中 violation＝各接受區間外的（縮放後）距離；它讓最佳化器在 `D = 0` 的平台上仍有方向。

**不可行**：沒有任何點同時滿足所有窗口／限制時，回傳「違反最小」的點，`feasible=False`、**D = 0**、`violations` 列出哪些目標被違反多少，`warnings[0]` 以 `INFEASIBLE` 開頭；`info["D_objectives"]` 保留只看目標的值。

## 3. 方法

| 方法 | 內容 |
|---|---|
| `optimize(problem, "slsqp")`（預設） | scipy SLSQP，20 個 Sobol 起點（含中心點）；`info["starts_reaching_best"]` 記錄有幾個起點找到最佳值 |
| `optimize(problem, "ga")` | 自行實作的實數編碼 GA：二元錦標賽、SBX（η = 15、p = 0.9）、多項式突變（η = 20、p = 1/n）、菁英保留；族群 80、120 代；可用 SLSQP 收尾（`polish`） |
| `pareto_nsga2(problem)` | 自行實作的 NSGA-II（非支配排序＋擁擠距離＋約束支配）；族群 100、150 代。回傳 `ParetoResult`：`select("desirability"/"knee"/"weights")` 挑折衷點 |
| `pareto_pymoo` / `solve_pymoo_ga` | pymoo adapter（選用 extra `opt`）：使用同一組目標與限制函數 |

* 所有隨機由 `seed` 控制，同 seed 同結果（有測試）。
* **對目標函數平坦的自由輸入**（不影響任何目標）會在「目標不變差」的條件下移到允許範圍的中心（`recenter_flat_inputs=True`），避免出現任意值。
* **Pareto 目標**：Maximize → −y、Minimize → y、Target → |y − value|；Bounds 與接受區間只作為約束（Deb 的約束支配：可行點支配不可行點；兩個不可行點比違反量）。

## 4. 外插與可信度

結果附帶 `extrapolation`：以槓桿值 `h(x) = f(x)'(X'X)⁻¹f(x)` 對**訓練 run 的最大槓桿值**的比（> 1 表示超出已驗證資料），以及是否在 coded 範圍之外；超出時 `warnings` 會寫 `EXTRAPOLATION`。輸入落在允許範圍邊緣時也會提醒。
**最佳點是「模型的」最佳點：請用確認實驗驗證。** 混合模型的 ML 修正部分沒有校準過的不確定性（`uncalibrated_ml`），警告中會標示。

## 5. 驗證範圍（誠實聲明）

已驗證（pytest）：desirability 在各端點與 shape 的手算值、composite 的加權幾何平均；**解析最佳點**（SLSQP 到 1e-4、GA 到 2e-2）；固定輸入、子範圍（最佳點移到邊界）、目標帶、硬性限制（最佳點 z = 0.4 的手算）、不可行回報；兩個衝突響應的折衷解與**窮舉網格**一致（權重 1:1 → z = 0、2:1 → z = 1/3）；SLSQP 的多個最大值；GA 運算子不出界、菁英保留使歷程不變差；NSGA-II 的支配與擁擠距離手算例、向量化支配矩陣與純量版本逐元素相同、對**已知解析前緣** `f₂ = (1 − √f₁)²` 的偏差 < 2×10⁻³ 且涵蓋整個前緣；約束縮小前緣；外插旗標；最佳化模組不匯入資料集類別。
**未驗證 / 限制**：
* SLSQP 與 GA 都是**啟發式**，不保證全域最佳；多峰問題以多起點緩解（`starts_reaching_best` 可看可靠度）。
* **pymoo adapter 沒有在開發環境執行過**（沙箱沒有 pymoo），依 pymoo 0.6 API 撰寫；需要 pymoo 的測試在未安裝時略過，請在你的環境實測；需在 `pyproject.toml` 加入 extra `opt = ["pymoo>=0.6"]`（附工具腳本）。
* 驗證門檻是預設提議；混合模型（ML 修正）可能不平滑，SLSQP 可能表現較差，建議改用 GA。
* 沒有和外部最佳化軟體做數值對照。
* 離散／類別因子與非線性約束條件（除了響應上下限）未實作。
