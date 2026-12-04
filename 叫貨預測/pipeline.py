"""#27 AI 預測來客數備貨量：一鍵跑完整流程，結果寫到 output/ 供儀表板與 Agent 工具讀取。

    python pipeline.py        # 預設店（STORE 環境變數，預設 c01）；先跑過 python -m data.generate
    python pipeline.py c01    # 指定一家店；all = stores.yaml 裡全部

流程：讀資料 → 滾動回測（來客數、食材用量）→ 經驗法 vs 模型叫貨回測（選各類別的 k）
      → 用全部歷史訓練正式模型 → 寫出 model.pkl、summary.json 與回測明細
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings

import pandas as pd

from engine.ordering import compare_policies
from forecast.backtest import rolling_backtest
from forecast.models import DailyLGBM
from forecast.prepare import STORE, booked_table, covers_panel, data_dir, load_config, load_stores, load_tables, make_rows, output_dir

warnings.filterwarnings("ignore")


def main(store: str = STORE) -> dict:
    t0 = time.time()

    def step(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    cfg, t = load_config(store), load_tables(data_dir(store))
    OUTPUT_DIR = output_dir(store)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    end = t["covers"].date.max()
    step(f"資料讀取完成：{t['covers'].date.nunique()} 天、{len(t['ingredients'])} 種食材")

    bt = rolling_backtest(t, cfg)
    s = bt["scores"]
    keep = ["series", "date", "h", "origin", "p10", "p50", "p90", "covers", "baseline", "cold_front"]
    bt["covers"][keep].to_csv(OUTPUT_DIR / "covers_backtest.csv", index=False, encoding="utf-8-sig")
    step("滾動回測完成")

    pol = compare_policies(t, cfg, bt["fc"], bt["start"])
    pol["summary"].to_csv(OUTPUT_DIR / "policy_summary.csv", index=False, encoding="utf-8-sig")
    pol["frontier"].to_csv(OUTPUT_DIR / "policy_frontier.csv", index=False, encoding="utf-8-sig")
    step("經驗法 vs 模型叫貨回測完成")

    panel = covers_panel(t)
    model = DailyLGBM().fit(make_rows(panel, t["calendar"], booked_table(t)))
    with open(OUTPUT_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    step("正式模型訓練完成")

    ps = pol["summary"].set_index("policy")
    checks = {
        "明天來客數 WAPE 比經驗法低 ≥20%": bool(s["covers_improvement"] >= 0.20),
        "P10–P90 覆蓋率 70%–90%": bool(0.70 <= s["coverage"] <= 0.90),
        "報廢金額低於經驗法": bool(ps.at["模型法", "waste_amount"] < ps.at["經驗法", "waste_amount"]),
        "86 次數不增加": bool(ps.at["模型法", "stockouts"] <= ps.at["經驗法", "stockouts"]),
    }
    summary = {
        "store_id": store, "store": cfg["store_name"], "brand": cfg["brand"], "city": cfg["city"], "today": str(end.date()),
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "scores": s, "policy": pol["summary"].to_dict("records"), "k_by_category": pol["k_by_category"],
        "checks": checks, "runtime_sec": round(time.time() - t0, 1),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 驗收 ===")
    for k, v in checks.items():
        print(f"  {'✅' if v else '❌'} {k}")
    print(f"  來客數 WAPE：明天 {s['covers_wape_h1']:.3f}、7 天後 {s['covers_wape_h7']:.3f}、"
          f"經驗法 {s['covers_wape_baseline']:.3f}（改善 {s['covers_improvement']:.0%}）；覆蓋率 {s['coverage']:.0%}")
    u = s["usage_wape_h1"]
    print(f"  食材用量 WAPE（成本加權、明天）：兩層 {u['two_layer']:.3f}、直接預測 {u['direct']:.3f}、經驗法 {u['baseline']:.3f}")
    print(pol["summary"].round(3).to_string(index=False))
    print(f"  各類別安全庫存倍數 k：{pol['k_by_category']}")
    return summary


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else STORE
    for s in (load_stores() if arg == "all" else [arg]):
        main(s)
