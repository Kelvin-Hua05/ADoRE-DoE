# Phase 4：最終 RSM 建模與診斷

範圍：多項式（一階 / 含交互作用 / 二階）OLS、係數表（SE、CI、VIF）、模型統計量、ANOVA（Type III）與 Lack-of-Fit、Stepwise / AICc / BIC 選項、hierarchy 約束、明確方程式（coded 與實際單位）、殘差與影響力診斷。
**不做**（延至 v1.0 之後）：自動轉換與轉換後重新擬合、WLS；v0.4 只提供轉換與穩健性**診斷**（第 7 節）。

## 1. API

```python
import adore_doe as ad
from adore_doe import rsm

res = rsm.fit(ds, "Capacitance", model="quadratic")                       # 訓練 run；validation 不參與
res = rsm.fit(ds, "Capacitance", model="quadratic",
              selection={"method": "stepwise", "criterion": "p", "alpha_in": 0.10, "alpha_out": 0.10,
                         "hierarchy": "strong"})                         # 先選項再擬合
res.coef_table(); res.fit_statistics(); res.anova()
print(res.equation(coded=True)); print(res.equation(coded=False))        # coded / 實際單位
res.predict(Z, return_se=True)
d = res.diagnostics(); d.table; d.summary(); d.plot_normal(); d.plot_residual_vs_predicted()
```

## 2. 公式（coded 因子；p = 項數，n = run 數）

| 量 | 定義 |
|---|---|
| OLS | `β̂ = argmin‖y − Xβ‖²`（QR），`σ² = RSS/(n−p)`，`Cov(β̂) = σ²(X'X)⁻¹`，`t = b/SE`，`CI = b ± t₁₋α/₂,ₙ₋ₚ SE` |
| Std. Dev. / Mean / C.V.% | `√MSE` / `ȳ` / `100·Std.Dev/ȳ` |
| R² / Adj R² | `1 − RSS/SST` / `1 − [RSS/(n−p)]/[SST/(n−1)]` |
| PRESS / Predicted R² | `Σ(eᵢ/(1−hᵢᵢ))²`（精確的留一法）/ `1 − PRESS/SST` |
| Adeq Precision | `(max ŷ − min ŷ)/√(pσ²/n)`（設計點上） |
| VIF | 非常數欄相關矩陣之逆的對角線 |
| AIC / AICc / BIC | `n ln(RSS/n) + 2p` / `+ 2p(p+1)/(n−p−1)` / `n ln(RSS/n) + p ln n`（同一資料下各模型共有的常數略去；`aic_sm`、`bic_sm` 補上 `n(1+ln2π)`，等於 statsmodels 的數值） |

**誠實處理的情況**：模型不可識別 → `RankDeficientError`（列出被混淆的項，不用偽逆；`on_rank_deficient="drop"` 才會刪項並記錄）；殘差自由度為 0 → SE / t / p / CI / 預測 R² 為 NaN 並警告；槓桿值 = 1 → 學生化殘差與 Cook's D 為 NaN 並說明。

## 3. ANOVA 與 Lack-of-Fit

Model / 各項採 **Type III（partial）平方和**：`SSⱼ = RSS(去掉 j) − RSS(完整)`，`F = SS/MSE`（1 個 df 時等於係數 t 的平方，p 值相同）。
Lack-of-Fit 需要**純誤差**：`SS_PE = Σ_g Σ_{i∈g}(yᵢ − ȳ_g)²`，`df_PE = n − G`（G = 不同設定數），`SS_LOF = RSS − SS_PE`，`df_LOF = (n−p) − df_PE`。
**沒有重複點（例如 ADR-010 的 CCD 只有 1 個中心點）或 `df_LOF = 0` 時，LOF 回報「NOT AVAILABLE」與原因，不會硬算。**

## 4. 選項（`rsm.select_terms`）

| 準則 | 規則 |
|---|---|
| `p`（預設；α_in = α_out = 0.10） | 進入：p 值最小且 < α_in；移除：p 值最大且 > α_out |
| `aicc` / `bic` / `aic` | 只在準則值下降（> 1e-9）時移動 |

`method`：`stepwise` / `forward` / `backward`。**`hierarchy="strong"`（預設）**：項與其缺少的 parents 一起進入（候選項在「加入 parents 後的模型」中評估；p 準則用候選項自己的 p 值），且有 child 存在時不可移除 parent；`"none"` 不設限。可用 `force` 保留指定項。每一步都記錄在 `SelectionResult.history`。
這是**貪婪搜尋**，不保證最佳子集；選模後的 p 值與信賴區間偏樂觀（選擇與檢定用了同一份資料）。

## 5. 診斷

`hᵢᵢ`（hat 對角線）、內部學生化 `rᵢ = eᵢ/(σ√(1−hᵢᵢ))`、外部學生化 `tᵢ = rᵢ√((n−p−1)/(n−p−rᵢ²))`、Cook's D `= rᵢ²h/(p(1−h))`、DFFITS。旗標：outlier（`tᵢ` 的 Bonferroni 調整 p < 0.05）、高槓桿（h > 2p/n）、influential（D > 1）。常態性：外部學生化殘差的 Shapiro–Wilk；變異數：|殘差| 與預測值的 Spearman 相關。圖：Normal plot、Residual vs Predicted / Run / Factor、Predicted vs Actual（需要 `[plot]`）。
**Shapiro–Wilk 套用在學生化殘差上只是近似**：模擬（n = 40、p = 10、高斯誤差）的誤報率約 10%（名目 5%），對指數誤差的檢出力約 75%。請把它當作警示，不要當作精確的檢定。

## 6. 驗證範圍（誠實聲明）

* **教科書對照（Montgomery, *Design and Analysis of Experiments*, RSM 章節的化學製程範例）**：資料憑記憶輸入。二階模型的四個因子點的排列，我以窮舉 576 種排列比對：**只有一種排列**能同時重現書中六個係數（79.94、0.995、0.515、−1.376、−1.001、0.25）。程式算出 79.94、0.9951、0.5152、0.25、−1.3764、−1.0013；純誤差 SS = 0.2120（df 4）、LOF 不顯著；第一階含中心點的範例：係數 40.44 / 0.775 / 0.325、純誤差 SS = 0.1720、A 與 B 的 SS = 2.4025 / 0.4225。**請對照你手邊的原書再核對一次資料表。**
* 與獨立的 NumPy / SciPy 公式對照：係數、SE、t、p、CI、R²、PRESS（與逐筆留一重擬合）、VIF、診斷量（外部學生化殘差與逐筆重擬合）。
* LOF 檢定的校準：3000 次模擬，名目 5% / 10% / 50% 的拒絕率為 4.6% / 10.1% / 49.6%。
* **statsmodels 交叉驗證**：測試已寫好（係數、SE、p、CI、R²、AIC/BIC、hat、PRESS、學生化殘差、Cook's D、DFFITS），**在安裝了 statsmodels 的環境才會執行**。開發沙箱沒有 statsmodels，所以這些測試我**尚未實際執行過**。
* **未與 R 的 `rsm` 對照**（沙箱無 R、無網路），因此不宣稱與 R 一致。
* 限制：二階以內的多項式（`parents` 只定義到二階項）；Type III 平方和在存在高階項時與「邊際」解讀不同；Stepwise 為貪婪搜尋。

## 7. v0.4：轉換與穩健性診斷（只診斷、不改變模型）

`res.transform_diagnostics()`、`res.robust_coef_table("HC3")`、`boxcox_profile(res)`、`breusch_pagan(res)`。**這些只報告：不轉換回應、不重新擬合，OLS 係數、預測、最佳化、蒙地卡羅、驗證閘門與殘差修正完全不受影響**（有測試逐項比對呼叫前後的結果）。

| 診斷 | 定義 |
|---|---|
| **Box-Cox profile** | 對 `y⁽λ⁾ = Xβ + e`，`l(λ) = −(n/2)·ln(RSS(λ)/n) + (λ−1)·Σ ln yᵢ`；λ̂ 為最大值，`(1−α)` 信賴區間 `{λ : l(λ) ≥ l_max − χ²₁,₁₋α/2}`；另有 λ = 1 與 λ = 0 的概似比檢定。**要求 y > 0**，否則回報「不適用」與原因；殘差自由度為 0 也不適用；搜尋範圍預設 [−3, 3]，區間碰到邊界時標示 open |
| **Breusch–Pagan（Koenker 版，自行實作）** | 對 `uᵢ = eᵢ²` 做輔助迴歸，`LM = n·R²_aux ~ χ²(df)`。兩種變數：`fitted`（`[1, ŷ]`，df = 1，預設）與 `model`（整個模型矩陣，df = p−1，與 statsmodels 預設相同）。樣本小或 df 佔比高時標示 `low_power` |
| **殘差與預測值的關係** | 既有的 Spearman（\|殘差\| 對預測值）與常態性（Shapiro–Wilk，近似） |
| **HC3 穩健標準誤（僅報告）** | `Cov = (X'X)⁻¹ X' diag(eᵢ²/(1−hᵢᵢ)²) X (X'X)⁻¹`；表中同時列出 OLS 與 HC3 的標準誤、比值、CI、p 值（t 分布，df = n−p）。任一槓桿值 ≈ 1 或沒有殘差 df 時回傳 NaN、發出警告並在 `attrs["reason"]` 說明 |
| **轉換建議** | 依上述結果產生文字建議（每則有固定的 `code`，供報告翻譯）；永遠附上「只是診斷」的聲明 |
| **尺度標記** | `RSMResult.response_scale = "original"`、`ValidatedSurrogate.response_scale`：模型擬合的是原始尺度的回應。轉換尺度與原始尺度的 R² 不可混用（v0.4 沒有轉換尺度的模型，此標記是為了往後的功能預留） |

### 7.1 這些診斷能做到什麼、做不到什麼（模擬實測）
* **Box-Cox 區間涵蓋真實 λ 的比例**（95% 區間，100 個資料集 × 3 種情境）：97 / 99 / 96 %。
* **檢定力取決於非線性的強度**：對數常態資料排除 λ = 1 為 100/100；溫和的平方根關係只有 45/100；**加性資料（y 的範圍相對於水準很窄）無法分辨 λ = 1 與 log（排除 λ = 0 僅 1/100）**。所以「區間包含 1」不代表不需要轉換。
* **Breusch–Pagan 的型一錯誤率**：n = 40 / 80 時 3.7–6.3 %（名義 5 %）；**檢定力**：異質變異（變異隨預測值指數成長）下 `fitted` 版 70–75 %，`model` 版 84–99.7 %。同變異資料中，兩種提示任一出現的誤報率 5.5 %。
* **Box-Cox 區間涵蓋整個搜尋範圍**（資料無法決定 λ，例如 y 的範圍相對於水準很窄）時，建議是 `boxcox_uninformative`（「沒有資訊量，不是不需要轉換」），而不是「λ = 1 在區間內」。
* 殘差自由度少於 10 時會附上「檢定力低」的提醒；沒有顯著**不是**變異數固定的證據。
* 轉換建議是**提醒而非決策**；HC3 在非常小的樣本仍可能偏樂觀。

### 7.2 驗證範圍（誠實聲明）
* **已驗證（pytest，已執行）**：Box-Cox 的 profile 與獨立的暴力實作一致；在**只有截距**的特例下與 `scipy.stats.boxcox_llf`、`scipy.stats.boxcox(alpha=0.05)` 的 λ̂ 與信賴區間逐項吻合；信賴區間端點滿足 `l(λ) = l_max − 1.9207`；λ̂ 對 y 的縮放不變；Breusch–Pagan 等於手算的輔助迴歸（含完全線性的 LM = n 例子）；HC3 等於矩陣公式；呼叫診斷前後的模型與下游結果完全相同。
* **已撰寫但在我的環境尚未執行**（沙箱沒有 statsmodels；需在你的環境執行）：Breusch–Pagan 對 `statsmodels.stats.diagnostic.het_breuschpagan`、HC3 的共變異數與標準誤對 `get_robustcov_results(cov_type="HC3")`。
* **未對照 R**。
* 不在範圍內：Yeo-Johnson、White 檢定、其他 HC 類型（HC0–HC2）、轉換後重新擬合、WLS。

