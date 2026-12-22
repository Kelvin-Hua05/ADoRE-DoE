<div align="center">

# 🧪 ADoRE-DoE

**Adaptive Design of Experiments with Residual Enhancement — 從 Screening、自適應實驗設計、RSM 建模、ML 殘差修正到最佳化與敏感度分析的一站式 DoE 工具包**

*An end-to-end adaptive DoE toolkit: Screening → RSM Design → Active Learning → RSM Modeling → ML Residual Correction → Benchmark → Optimization → Sensitivity Analysis*

[![PyPI](https://img.shields.io/pypi/v/adore-doe.svg)](https://pypi.org/project/adore-doe/)
[![Python](https://img.shields.io/pypi/pyversions/adore-doe.svg)](https://pypi.org/project/adore-doe/)
[![CI](https://github.com/Kelvin-Hua05/ADoRE-DoE/actions/workflows/ci.yml/badge.svg)](https://github.com/Kelvin-Hua05/ADoRE-DoE/actions)
[![codecov](https://codecov.io/gh/Kelvin-Hua05/ADoRE-DoE/branch/main/graph/badge.svg)](https://codecov.io/gh/Kelvin-Hua05/ADoRE-DoE)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://kelvin-hua05.github.io/ADoRE-DoE)

[快速開始](#-快速開始) · [功能特色](#-功能特色) · [文件](#-文件與索引) · [Roadmap](#-roadmap)

</div>

---

> ⚠️ **狀態：Pre-alpha（Phase 7 完成）** 已實作 **Core（含 seed 管理）、Screening、RSM Design、Active Learning（Module 1）、RSM 建模與診斷**（多項式 OLS、ANOVA / Lack-of-Fit、Stepwise / AICc / BIC、hierarchy、診斷）、**ML 殘差修正（Module 2）**（OOF 殘差、GP / MLP / SVR、不修正回退）、**四組 Benchmark**（合成資料；固定預算與目標準確度、多 seed、右設限、停止點模式）與 **最佳化與敏感度分析**（驗證閘門、Desirability / SLSQP / GA / NSGA-II、蒙地卡羅 / Tornado / Sobol）。其餘為 **Pipeline 與報告輸出（v1.0）**，**尚未實作**；自動轉換與 WLS（v0.4 只提供轉換與穩健性診斷）延至 v1.0 之後，Random Forest 殘差模型依 ADR-011 延後。下文所有功能皆標示實作狀態，**未標示 ✅ 者都不能使用**；PyPI、CI、Codecov、Docs 徽章在對應服務建立前可能顯示為未知或失敗，屬預期狀態。

## 📖 簡介

ADoRE-DoE 把「實驗點怎麼選」與「模型怎麼補」整合成單一 Python 工具包，目標是用**最少的昂貴實驗**達到預先設定的預測準確度，同時保留傳統 RSM 的可解釋性（明確方程式、ANOVA、Lack-of-Fit）：

1. **Screening**：Plackett-Burman、Fractional Factorial 篩選關鍵因子
2. **RSM Design**：CCD、I-optimal（含 D-optimal 對照）、Augmentation
3. **Active Learning（Module 1）**：以 GPR 代理模型序貫建議下一個實驗點，目標是全域預測改善
4. **RSM 建模與診斷**：二階多項式、Stepwise、AICc / BIC、ANOVA、Lack-of-Fit、殘差診斷、轉換與穩健性診斷（Box-Cox、Breusch–Pagan、HC3）
5. **ML 殘差修正（Module 2）**：`ŷ_final = ŷ_RSM + ê_ML`，以 out-of-fold 殘差避免洩漏
6. **Benchmark**：四組對照量化「Adaptive DOE」與「Residual Enhancement」各自與合併的效益
7. **最佳化**：Desirability、SQP、GA、NSGA-II
8. **敏感度分析**：Perturbation、Tornado、Sobol、Morris、Monte Carlo 穩健性分析

### 為什麼做這個？

傳統 DOE 一次決定整組實驗點，不會根據已得資料調整；傳統 RSM 的多項式模型在曲率複雜時，殘差中常含有結構性訊號。ADoRE-DoE 同時處理這兩件事：實驗點「怎麼選」（Adaptive DOE），以及模型「怎麼補」（Residual Enhancement），並在相同條件下做公平對照。

## ✨ 功能特色

| 階段 | 功能 | 狀態 |
|------|------|:----:|
| 套件骨架 | `import adore_doe`、`adore_doe.__version__` | ✅ |
| Core | 因子 / 響應 / 資料集結構（多響應共用同一 X）、顯式 seed 管理（root seed＋具名子串流，記錄於 `info`） | ✅ |
| Screening | Plackett-Burman、Fractional Factorial、主效應 / Pareto / Half-normal | ✅ |
| RSM 設計 | CCD（face-centered）、I-optimal（主要）、D-optimal（對照）、Augmentation、線性約束區域、FDS plot | ✅ |
| **Active Learning** | GPR 代理、Max Predictive Variance、IVR、I-optimal Augmentation、批次建議、多響應停止條件 | ✅ |
| RSM 建模 | 一階 / 二階模型、Stepwise、AICc / BIC、Hierarchy 約束、ANOVA、Lack-of-Fit | ✅ |
| 殘差診斷 | Normal plot、Residual vs Predicted / Run / Factor、Cook's D、Leverage、DFFITS、Box-Cox profile、Breusch–Pagan、HC3 穩健標準誤（只診斷，不轉換） | ✅ |
| 統計修正 | 轉換後重新擬合、WLS（v0.4 只做診斷與建議；估計流程延至 v1.0 之後） | 📋 |
| **ML 殘差修正** | GP / ANN（MLP）/ SVR（RF 依 ADR-011 延後）、OOF 殘差、「不修正」回退、獨立驗證集評估 | ✅ |
| **Benchmark** | 四組比較（固定 run 預算 / 目標準確度）、多種子重複、右設限、停止點模式（皆為合成資料） | ✅ |
| 最佳化 | 只接受通過驗證的 RSM surrogate；Desirability 單一折衷解（預設）、SLSQP、GA、NSGA-II（Pareto，進階）、外插警告、不可行回報；pymoo adapter（選用，尚未實測） | ✅ |
| 敏感度分析 | 蒙地卡羅（截尾常態輸入 + RSM 係數不確定性）、最佳化前後比較、Tornado、Sobol'（Morris 延後） | ✅ |
| 報告 | HTML / PDF / Excel 自動輸出 | 📋 |
| Pipeline | YAML 設定一次串接全流程 | 📋 |

✅ 已完成　🚧 開發中　📋 規劃中

## 🔄 整體流程

```
[選用] Screening（PB / Fractional Factorial）
        │
        ▼
RSM Design（CCD / I-optimal / …）──► 初始實驗資料
        │
        ▼
Module 1：Active Learning（GPR 代理模型，可獨立執行）
   訓練 → 候選點 → 全域評估 → acquisition → 建議下一點 / 批次
   → 取得新實驗結果 → 更新 → 檢查停止條件 → 重複
        │  累積實驗資料
        ▼
最終 RSM 建模（多項式、Stepwise、AICc / BIC、ANOVA、LOF、診斷）
        │
        ▼
Module 2：ML 殘差修正（可在給定 RSM 與資料時獨立執行）
        │
        ▼
Benchmark（四組比較）   最佳化（Desirability / SQP / GA / NSGA-II）   敏感度分析
```

詳細圖示見 [`docs/architecture.md`](docs/architecture.md)。

## 📦 安裝

目前**尚未發佈到 PyPI**，僅支援從原始碼安裝（**需求**：Python ≥ 3.10）：

```bash
git clone https://github.com/Kelvin-Hua05/ADoRE-DoE.git
cd ADoRE-DoE
pip install -e ".[dev]"
pytest
```

核心依賴只有 numpy、scipy、pandas；畫圖需要 `pip install -e ".[plot]"`（matplotlib）。

發佈後預計提供（📋 尚不可用）：

```bash
pip install adore-doe
pip install "adore-doe[plot]"
```

## 🚀 快速開始

**目前可用的 API（Phase 1：Core + Screening）：**

```python
import adore_doe as ad

factors = [ad.Factor("A", 0.1, 0.3), ad.Factor("B", 10, 20), ad.Factor("C", 1, 5)]
design = ad.screening.plackett_burman(factors, runs=8, center_points=3, randomize=True, seed=1)
design.to_csv("design.csv")                               # 依執行順序匯出
design.add_response("Yield", values)                      # 或 order="run"（依執行順序填）
effects = ad.screening.main_effects(design, "Yield", alpha=0.05)
result = ad.screening.screen(effects, criterion="bonferroni")
result.plot_pareto(); result.plot_half_normal()           # 需要 [plot]
result.selected_factors                                   # 進入 RSM Design 的候選因子（不是定論）
```

**RSM Design（Phase 2）：**

```python
from adore_doe import design

d_ccd = design.ccd(factors, center_points=1)                       # face-centered，2^k + 2k + 1 runs
d_i   = design.i_optimal(factors, "quadratic", runs=15, seed=1)    # 主要設計；runs 無預設值
d_d   = design.d_optimal(factors, "quadratic", runs=15, seed=1)    # 比較用
aug   = design.augment(d_i, 3, criterion="I", seed=2)              # 只建議、不執行模擬
design.plot_fds({"CCD": design.fds(d_ccd, seed=1), "I-opt": design.fds(d_i, seed=1)})
```

範例：[`examples/02_rsm_design.ipynb`](examples/02_rsm_design.ipynb)；規格與限制：[`docs/rsm_design.md`](docs/rsm_design.md)。

**Active Learning（Phase 3）：**

```python
from adore_doe import active_learning as al

stop = al.MultiResponseStopping(n_max=30, response_min_r2=0.90, aggregate_r2=0.93, batch_size=2)
L = al.ActiveLearner(ds, ["C", "R"], stop, strategy="ivr", seed=7)   # ds: 已含初始 run 與響應的資料集
decision = L.assess()                 # GPR + 交叉驗證預測 R² + 停止判斷
if not decision.stop:
    sel = L.recommend()               # 只建議，不執行模擬
    L.update(sel.points, my_simulation(sel.points))
```

範例：[`examples/03_active_learning.ipynb`](examples/03_active_learning.ipynb)；規格、策略比較結果與限制：[`docs/active_learning.md`](docs/active_learning.md)。

**RSM 建模與診斷（Phase 4）／ML 殘差修正（Phase 5）：**

```python
from adore_doe import rsm, residual

res = rsm.fit(ds, "C", model="quadratic", selection={"method": "stepwise", "criterion": "p"})
res.anova(); res.fit_statistics(); print(res.equation(coded=False)); res.diagnostics().summary()

h = residual.fit(ds, "C", seed=7)             # y_RSM + lambda * e_ML，殘差目標為 out-of-fold
h.report; h.evaluate(Z_val, y_val)             # 一律用獨立驗證資料評估
```

範例：[`examples/04_rsm_modeling.ipynb`](examples/04_rsm_modeling.ipynb)、[`examples/05_residual_correction.ipynb`](examples/05_residual_correction.ipynb)；規格與限制：[`docs/rsm.md`](docs/rsm.md)、[`docs/residual.md`](docs/residual.md)。

**四組 Benchmark（Phase 6，合成資料）：**

```python
from adore_doe import benchmark as bm

cfg = bm.BenchmarkConfig(budgets=(15, 20, 25, 30), n0=12, seeds=range(10))
df = bm.run_benchmark(bm.get_problem("structural_residual"), cfg, out_csv="bench.csv")
bm.fixed_budget_table(df, "mean_nrmse")                           # 各組、各預算：mean ± std、median、IQR
bm.target_summary(bm.runs_to_target(df, tau_each=0.95))           # 達標 k/N 與 Kaplan-Meier 中位數（右設限）
bm.paired_table(df)                                               # 同 seed 配對比較（Holm 校正）
```

範例：[`examples/06_benchmark.ipynb`](examples/06_benchmark.ipynb)；baseline 定義、結果（含對本專案不利的部分）與限制：[`docs/benchmark.md`](docs/benchmark.md)。

**最佳化與敏感度分析（Phase 7）：**

```python
from adore_doe import optimize as opt, sensitivity as sens

sur = opt.ValidatedSurrogate.from_dataset(ds, ["C", "R", "Delay"])        # 驗證不通過會報錯，不會靜默繼續
problem = opt.OptimizationProblem(
    sur,
    inputs={"Thickness": opt.Fixed(50.0)},                                # 其餘輸入由最佳化器在範圍內自由選擇
    goals={"C": opt.Target(1.30, 0.15), "R": opt.Minimize(), "Delay": opt.Bounds(high=75.0)})
best = opt.optimize(problem)                                             # 單一折衷解；進階：opt.pareto_nsga2(problem)

dist = sens.InputDistribution(factors, {"Width": 0.5, "Spacing": 0.4, "Thickness": 1.0})   # 輸入的 σ（實際單位）
ba = sens.before_after(sur, current_setting, best, dist,
                       specs={"C": opt.Target(1.30, 0.15)})              # 10,000 次蒙地卡羅，含 RSM 係數不確定性
ba.summary; ba.joint                                                     # Mean / STD / CV / P5 / P50 / P95 / P(meet)
sens.tornado(sur, best.setting, "sigma", dist); sens.sobol_surrogate(sur, mode="range")
```

範例：[`examples/07_optimization_sensitivity.ipynb`](examples/07_optimization_sensitivity.ipynb)；方法、驗證範圍與限制：[`docs/optimization.md`](docs/optimization.md)、[`docs/sensitivity.md`](docs/sensitivity.md)。

Screening 範例：[`examples/01_screening.ipynb`](examples/01_screening.ipynb)；方法與限制：[`docs/screening.md`](docs/screening.md)。

**以下為概念性流程（pseudocode），Phase 2 以後的呼叫都尚未實作，僅用於說明預期用法：**

```python
import adore_doe as ad

# 1. 定義因子與響應
factors = [
    ad.Factor("Width",   low=0.1, high=0.5, unit="um"),
    ad.Factor("Spacing", low=0.1, high=0.5, unit="um"),
    ad.Factor("Height",  low=0.2, high=1.0, unit="um"),
]
responses = [ad.Response("C"), ad.Response("R")]

# 3. RSM 初始設計（I-optimal）
initial = ad.design.rsm_design(factors, method="i_optimal", n_runs=15, seed=0)

# 4. Module 1：Active Learning 迴圈
al = ad.active_learning.Loop(
    surrogate="gpr",
    acquisition="ivr",
    batch_size=2,
    stopping=ad.StoppingRule(min_r2_each=0.90, min_r2_aggregate=0.95, max_runs=40),
    seed=0,
)
dataset = initial
while not al.stopped(dataset):
    next_points = al.recommend(dataset)
    dataset = dataset.add(run_experiment(next_points))   # 使用者自行執行實驗

# 5. 最終 RSM 建模與診斷
rsm_model = ad.rsm.fit(dataset, selection="aicc")
rsm_model.anova()
rsm_model.diagnose()

# 6. Module 2：ML 殘差修正（OOF）
hybrid = ad.residual.fit(rsm_model, dataset, learner="gpr", cv="oof")

# 7. 最佳化與敏感度分析（已實作的 API 見下方「最佳化與敏感度」）
sur = ad.optimize.ValidatedSurrogate.from_dataset(dataset, ["C", "R"])      # 通過驗證的 RSM surrogate
best = ad.optimize.optimize(ad.optimize.OptimizationProblem(sur, goals={"R": ad.optimize.Minimize()}))
ad.sensitivity.before_after(sur, current_setting, best, dist)
```

預計提供的 Pipeline 用法（📋）：

```python
pipe = ad.Pipeline.from_yaml("config.yaml")
pipe.run()
pipe.report("report.html")
```

## 🧭 核心模組說明

### Module 1 — Active Learning（最高優先）

- 輸入初始 RSM 實驗資料 → 以 **GPR** 為初始代理模型 → 建議下一個實驗點或一批實驗點。
- 目標是 **Global Prediction Improvement**，**不是**單純挑預測不確定度最高的點。
- 預計研究的策略：Maximum Predictive Variance、Integrated Predictive Variance Reduction、I-optimal Augmentation，以及其他以全域預測為導向的 acquisition。
- **不依賴**最終 RSM 建模模組或 Module 2；**GA 不屬於** Active Learning。

### RSM Design 與 I-optimal 整合

- 初始設計必須是 RSM-based：CCD、I-optimal，必要時其他 optimal design。
- Screening 為選用前置階段；已知關鍵因子時可直接進入 RSM Design。
- **I-optimal 不是獨立開發階段**，而是整合在 RSM Design、Design Augmentation 與 Sequential Design 中；I-optimality 為主要準則，D-optimality 保留作比較。
- 經典線性模型的 I-optimality 與 GPR 預測不確定度**不可視為數學等價**（見 [`docs/research_methodology.md`](docs/research_methodology.md) §4）。

### 最終 RSM 建模

一階 / 二階多項式、Stepwise、AICc / BIC、Hierarchy 約束、ANOVA、Lack-of-Fit、模型統計量、殘差診斷與轉換診斷（Box-Cox、Breusch–Pagan、HC3；轉換與 WLS 的估計流程延後）。最終模型必須保有**明確的數學方程式**與統計可解釋性。

### Module 2 — ML 殘差修正

對每個響應：`e_i = y_i − ŷ_RSM,i`，混合預測 `ŷ_final(x) = ŷ_RSM(x) + ê_ML(x)`。

- 候選模型：GPR、ANN、Random Forest、SVR 等；**不預設 ANN 最佳**。
- 使用 cross-validation 時，殘差目標必須由 **out-of-fold（OOF）RSM 預測**建立，避免 in-sample 洩漏。
- 保留獨立驗證 / 確認資料；以**泛化表現**而非訓練殘差下降評估。
- 統計層面的轉換 / WLS 屬於 RSM 建模，與 ML 殘差修正分開處理。

### 多響應停止條件

所有響應共用同一組實驗點，但**各自建模、各自評估**。停止需**同時**滿足：

- 每個響應的個別最小預測 R²（例：各 ≥ 0.90），**且**
- 聚合預測 R²（平均或加權平均，例：≥ 0.95），

或達到最大 run 預算（此時必須標示「目標未達成」）。訓練 R² 不得作為唯一停止依據；負的 R² 必須保留；無法計算時回報原因並視為未達標。

### 最佳化與敏感度分析

最佳化器**只使用通過驗證的 RSM surrogate**（`ValidatedSurrogate`），**不接受原始 DOE 資料**；單一折衷解（composite desirability）為預設，Pareto 前緣（NSGA-II）為進階功能。敏感度分析包含蒙地卡羅（輸入變動 + RSM 係數不確定性）、Tornado 與 Sobol'；Morris 延後。見 [`docs/optimization.md`](docs/optimization.md)、[`docs/sensitivity.md`](docs/sensitivity.md)。

## 📊 四組 Benchmark

| 組別 | 實驗設計 | 最終模型 |
|:--:|-----------------|------------------------------|
| A | Traditional DOE | RSM |
| B | Adaptive DOE | RSM |
| C | Traditional DOE | RSM + ML Residual Correction |
| D | Adaptive DOE | RSM + ML Residual Correction |

兩種比較方式：

- **固定 run 預算**（如 15 / 20 / 25 / 30 runs）：RMSE、MAE、R²。
- **目標準確度**：達標所需 run 數；未達標必須明確回報。

公平性要求：相同初始條件與初始 run 數、相同獨立驗證集、相同預算、可重現亂數種子、多種子重複並回報平均與標準差。

## 🗂 專案結構

目前實際存在：

```
ADoRE-DoE/
├── src/adore_doe/
│   ├── core/            # Factor / Response / ExperimentDataset / Experiment、seed 管理
│   ├── active_learning/ # GPR、預測 R²、停止條件、acquisition、ActiveLearner
│   ├── rsm/             # 多項式 OLS、ANOVA / LOF、Stepwise、方程式
│   ├── diagnostics/     # 殘差 / 影響力診斷與圖
│   ├── residual/        # OOF 殘差、GP / MLP / SVR、混合模型
│   ├── benchmark/       # 四組比較（合成問題、協定、統計、報表、停止點模式）
│   ├── optimize/        # 驗證閘門、desirability、SLSQP / GA / NSGA-II、pymoo adapter
│   ├── sensitivity/     # 蒙地卡羅、前後比較、Tornado、Sobol'
│   ├── design/          # CCD、I-/D-optimal、augmentation、候選集、約束區域、FDS
│   ├── screening/       # PB、Fractional Factorial、主效應、limits、篩選、圖表
│   └── exceptions.py
├── tests/
├── docs/
├── examples/
├── pyproject.toml
└── README.md
```

目標架構（**尚未建立**，各目錄於對應開發階段才建立，不預先建立空模組）：

```
src/adore_doe/
├── core/              # Factor / Response / Dataset、seed 管理          ← 已實作
├── screening/         # PB、Fractional Factorial、主效應分析          ← 已實作
├── design/            # CCD、I-/D-optimal、augmentation                ← 已實作
├── active_learning/   # GPR 代理、acquisition、停止條件                ← 已實作
├── rsm/               # 多項式模型、Stepwise、ANOVA、LOF（轉換、WLS 延後）   ← 已實作
├── diagnostics/       # 殘差圖、Leverage、Cook's D（含 Box-Cox、Breusch–Pagan、HC3 診斷）            ← 已實作
├── residual/          # ML 殘差修正（OOF）                                    ← 已實作
├── benchmark/         # 四組比較                                          ← 已實作
├── optimize/          # Desirability、SLSQP、GA、NSGA-II、外插警告                ← 已實作
├── sensitivity/       # Monte Carlo、Tornado、Sobol'（Morris 延後）                ← 已實作
├── report/            # HTML / PDF / Excel 輸出
└── pipeline.py        # 全流程串接
```

模組職責與依賴規則見 [`docs/architecture.md`](docs/architecture.md)。

## ✅ 驗證與可重現性

- Screening 已與獨立公式、SciPy 及 Montgomery 2⁴ 過濾速率範例的已知效應對照（資料為人工輸入，請對照原書）；**尚未與 R 參考實作（`rsm`、`AlgDesign`、`FrF2`）對照**，**不宣稱**與任何商業軟體相容，也不宣稱「已完整驗證」。詳見 [`docs/screening.md`](docs/screening.md) §5。
- 規劃的驗證方式：以教科書公開範例與 R 參考實作做數值回歸測試；通過後才會在文件中記載對照結果。
- 預計參考教科書：Montgomery, *Design and Analysis of Experiments*；Myers et al., *Response Surface Methodology*。
- 所有隨機程序（候選點、評估集、初始設計、CV 切分）都必須接受顯式 seed。

## 🗺 Roadmap

> 順序對應 [`docs/development_roadmap.md`](docs/development_roadmap.md)；各階段的測試與驗收標準以該文件為準。完成一項就把 `[ ]` 改為 `[x]`。

- [x] **v0.0** 套件骨架（`import adore_doe`、`adore_doe.__version__`、smoke test）
- [x] **v0.1** Core 資料結構 + Screening（Plackett-Burman、Fractional Factorial）+ 主效應分析

  - [x] Factor / Response / Dataset
  - [x] 顯式 seed 管理
  - [x] Plackett-Burman、Fractional Factorial
  - [x] 主效應 / Pareto / Half-normal
- [x] **v0.2** RSM Design + I-optimal 整合

  - [x] CCD
  - [x] I-optimal（主要）與 D-optimal（對照）
  - [x] Design Augmentation、FDS plot
- [x] **v0.3** Module 1：Active Learning ⭐ 最高優先

  - [x] GPR 代理模型
  - [x] Acquisition：Max Variance、IVR、I-optimal Augmentation
  - [x] 批次建議
  - [x] 多響應停止條件
- [x] **v0.4** 最終 RSM 建模與診斷

  - [x] 二階模型、Stepwise、AICc / BIC、Hierarchy 約束
  - [x] ANOVA、Lack-of-Fit
  - [x] 殘差診斷（Normal plot、Leverage、Cook's D、DFFITS …）
  - [x] 轉換與穩健性診斷：Box-Cox profile、Breusch–Pagan（Koenker）、HC3 穩健標準誤、轉換建議（**只診斷與建議，不自動轉換**）
  - ↪ 轉換後重新擬合與 WLS：延至 v1.0 之後（不屬於 v0.4；見 `SPEC_v0.4_v1.0.md`）
- [x] **v0.5** Module 2：ML 殘差修正

  - [x] OOF 殘差建立
  - [x] GP / ANN（MLP）/ SVR 候選模型（RF 依 ADR-011 延後）
  - [x] 獨立驗證集評估
- [x] **v0.6** 四組研究 Benchmark ⭐ 最高優先

  - [x] 固定 run 預算比較
  - [x] 目標準確度比較（右設限）
  - [x] 多種子重複與統計彙整
- [x] **v0.7** 最佳化與敏感度分析

  - [x] Desirability、SLSQP、GA、NSGA-II（pymoo adapter 為選用，尚未在開發環境實測）
  - [x] Monte Carlo、Tornado（取代 Perturbation）、Sobol'；Morris 延後
- [ ] **v1.0** Pipeline、報告輸出、穩定 API、完整文件

  - [ ] YAML Pipeline
  - [ ] HTML / PDF / Excel 報告
  - [ ] 以參考實作完成數值回歸驗證
  - [ ] 註冊 PyPI 套件名稱 `adore-doe`（查詢時尚未被註冊；建議盡早，避免被他人佔用）
  - [ ] 發佈 PyPI、啟用 CI / Codecov / Docs

詳見 [Projects](https://github.com/Kelvin-Hua05/ADoRE-DoE/projects) 與 [Issues](https://github.com/Kelvin-Hua05/ADoRE-DoE/issues)。

## 📚 文件與索引

| 文件 | 內容 |
|------|------|
| [`docs/architecture.md`](docs/architecture.md) | 架構圖、模組職責、資料流、介面草案 |
| [`docs/architecture_core_interfaces.md`](docs/architecture_core_interfaces.md) | 核心介面與 seed 管理（可併入 architecture.md §5） |
| [`docs/screening.md`](docs/screening.md) | Screening 的 API、統計定義、驗證範圍與限制 |
| [`docs/rsm_design.md`](docs/rsm_design.md) | RSM Design 的 API、§4.2 規格對照、seed 管理、驗證範圍與限制 |
| [`docs/rsm.md`](docs/rsm.md) | RSM 建模的公式、ANOVA / LOF、選項與 hierarchy、診斷、v0.4 轉換與穩健性診斷、教科書對照與限制 |
| [`docs/optimization.md`](docs/optimization.md) | 最佳化：驗證閘門、角色與目標、desirability、SLSQP / GA / NSGA-II、驗證範圍與限制 |
| [`docs/sensitivity.md`](docs/sensitivity.md) | 蒙地卡羅（輸入 + 模型不確定性）、前後比較、Tornado、Sobol'：方法、驗證與限制 |
| [`docs/benchmark.md`](docs/benchmark.md) | 四組 Benchmark：baseline 定義、協定與公平性、完整結果表（自動由 CSV 產生）、觀察與限制 |
| [`docs/residual.md`](docs/residual.md) | 殘差修正的方法、20-seed 驗證實驗（含未達預期的結果）與限制 |
| [`docs/active_learning.md`](docs/active_learning.md) | Active Learning 的 API、ADR 對照、acquisition、策略比較實驗（含未達預期的結果）、限制 |
| [`docs/research_methodology.md`](docs/research_methodology.md) | 數學目標、策略、停止條件、benchmark 方法 |
| [`docs/development_roadmap.md`](docs/development_roadmap.md) | 階段、依賴、測試、驗收標準 |
| [`docs/algorithm_decisions.md`](docs/algorithm_decisions.md) | ADR 形式的技術決策 |
| [`docs/repository_audit.md`](docs/repository_audit.md) | 舊版規劃的審查與遷移說明 |

開放的研究決策（Traditional DOE baseline 定義、多響應正規化方式、停止條件的 CV 偏誤、GPR 代理與最終 RSM 之間的模型不匹配）記錄於 `research_methodology.md` 與 `algorithm_decisions.md`。

## 🤝 貢獻

```bash
pip install -e ".[dev]"
pytest
```

- 🐛 回報 Bug：[開啟 Issue](https://github.com/Kelvin-Hua05/ADoRE-DoE/issues/new)
- 💡 功能建議：[Discussions](https://github.com/Kelvin-Hua05/ADoRE-DoE/discussions)

## 📝 引用

如果這個專案對你的研究有幫助，請引用：

```bibtex
@software{adore_doe,
  author  = {Kelvin-Hua05},
  title   = {ADoRE-DoE: Adaptive Design of Experiments with Residual Enhancement},
  year    = {2026},
  url     = {https://github.com/Kelvin-Hua05/ADoRE-DoE}
}
```

## 🙏 致謝

規劃中預計建立於以下開源專案之上（目前僅 numpy、scipy、pandas 為實際依賴；其餘為選用或尚未使用）：
[`statsmodels`](https://www.statsmodels.org) · [`scikit-learn`](https://scikit-learn.org) · [`pyDOE3`](https://github.com/relf/pyDOE3) · [`SALib`](https://github.com/SALib/SALib) · [`pymoo`](https://pymoo.org) · [`DEAP`](https://github.com/DEAP/deap)

## 📄 授權

本專案以 [MIT License](LICENSE) 授權。
