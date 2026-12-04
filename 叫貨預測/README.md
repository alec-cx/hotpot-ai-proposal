# 叫貨預測（程式碼）

這是「火鍋店的 AI 營運助理」模組一的核心程式：**預測來客數 → 換算食材用量 → 算出每家菜商的叫貨量**，並拿過去 8 週回測，跟經驗叫貨法比較。

資料全部由 `data/generate.py` 模擬產生，不含任何真實店家資料。

## 怎麼算

```
過去的來客、訂位、天氣、行事曆
        │
        ▼
① 來客數預測（forecast/models.py：DailyLGBM）
   LightGBM 分位數迴歸＋校準，預測未來 7 天每餐來客數 P10／P50／P90
        │
        ▼
② 食材用量（forecast/models.py：fit_rates、usage_forecast）
   近 28 天每客點餐量 × 氣溫與假日修正 × 配方表 → 每樣食材每天用量
        │
        ▼
③ 叫貨量（engine/ordering.py：order_qty）
   建議叫貨量 = ⌈ max(0, 覆蓋期間 P50 用量 + k × 安全庫存 − 到貨時可用庫存) ÷ 包裝量 ⌉ × 包裝量
   ・覆蓋期間：這次到貨到下次到貨前一天（依菜商配送日）
   ・可用庫存：現有庫存＋在途量，先進先出推演到到貨日，扣掉到貨前會用掉和會過期的量
   ・安全庫存：依預測的不確定範圍（P90 − P50）計算；k 依食材類別由回測挑選
   ・保存期短的食材有上限，避免叫太多放到過期
        │
        ▼
④ 回測（forecast/backtest.py、engine/ordering.py：compare_policies）
   滾動回測 8 週，逐日模擬庫存、到貨、過期、賣完，跟「上週同一天 × 1.1」的經驗法比較
```

| 檔案 | 內容 |
|---|---|
| `pipeline.py` | 一鍵跑完：讀資料 → 回測 → 比較兩種叫貨法 → 訓練正式模型 → 寫出結果 |
| `forecast/prepare.py` | 讀設定與資料表、做特徵（星期、假日、氣溫、寒流、發薪日、訂位…） |
| `forecast/models.py` | 來客數模型與食材用量換算 |
| `forecast/backtest.py` | 滾動回測與誤差計算（WAPE） |
| `engine/ordering.py` | 叫貨公式、庫存模擬、經驗法 vs 模型法比較 |
| `data/generate.py` | 產生 6 間店的模擬資料（POS、訂位、庫存、菜商…） |
| `data/config_hotpot.yaml`、`data/stores.yaml` | 品牌與各店的設定（菜單、配方、菜商、店家差異） |
| `vendor/shared22_generate.py` | 行事曆、國定假日、氣溫模擬 |

## 跑起來

需要 Python 3.12 以上。

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m data.generate c01     # 產生台北南京店的模擬資料（all = 6 間店）
$env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python.exe pipeline.py c01          # 回測＋訓練，約 1 分鐘
```

結果寫在 `output/c01/`：`summary.json`（驗收指標）、`policy_summary.csv`（兩種叫貨法比較）、`covers_backtest.csv`（逐日預測）、`model.pkl`（正式模型）。

## 台北南京店（c01）的執行結果

```
=== 驗收 ===
  ✅ 明天來客數 WAPE 比經驗法低 ≥20%
  ✅ P10–P90 覆蓋率 70%–90%
  ✅ 報廢金額低於經驗法
  ✅ 86 次數不增加
  來客數 WAPE：明天 0.103、7 天後 0.106、經驗法 0.230（改善 55%）；覆蓋率 80%
  食材用量 WAPE（成本加權、明天）：兩層 0.123、直接預測 0.131、經驗法 0.205
policy  waste_amount  stockouts    revenue  food_cost_rate
   經驗法       62278.2        429 12122071.0           0.247
   模型法       13308.8        149 12640871.0           0.246
```

「86」是餐飲業「賣完」的行話；stockouts 是賣完的次數（食材 × 天）。
