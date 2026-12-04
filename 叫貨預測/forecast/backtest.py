"""滾動回測：最後 8 週，每天打烊後預測未來 7 天（模擬真實的每日作業），每 7 天重新訓練一次。

指標：來客數 WAPE、食材用量 WAPE（依成本加權）、P10–P90 區間覆蓋率；分開看「明天」與「7 天後」。
基準：店長經驗法 = 上週同一天 × 1.1。對照組：每個食材直接用 LightGBM 預測（不經過來客數與配方表）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.ordering import bom_matrix, ingredient_frame

from .models import DailyLGBM, fit_rates, rate_table, usage_forecast
from .prepare import booked_table, covers_panel, make_rows, usage_panel


def wape(actual, pred, weight=1.0) -> float:
    ok = np.isfinite(actual) & np.isfinite(pred)
    return float((np.abs(actual - pred) * weight)[ok].sum() / max((actual * weight)[ok].sum(), 1e-9))


def _roll(rows: pd.DataFrame, origins: pd.DatetimeIndex, refit_every: int, **kw) -> pd.DataFrame:
    preds, model = [], None
    for i, o in enumerate(origins):
        if i % refit_every == 0:
            model = DailyLGBM(**kw).fit(rows[rows.date <= o])
        preds.append(model.predict(rows[rows.origin == o]))
    return pd.concat(preds, ignore_index=True)


def rolling_backtest(t: dict, cfg: dict, days: int = 56, refit_every: int = 7) -> dict:
    ing, items = ingredient_frame(t), t["menu_items"]
    B = bom_matrix(items, ing, t["bom"])
    dates = pd.DatetimeIndex(t["calendar"].date)
    panel = covers_panel(t)
    end = panel.date.max()
    origins = pd.date_range(end - pd.Timedelta(days=days), end)

    # --- 第一層：來客數
    cov = _roll(make_rows(panel, t["calendar"], booked_table(t)), origins, refit_every)
    cap = cov.series.map(cfg["store"]["capacity"]).to_numpy()[:, None]
    cov[["p10", "p50", "p90"]] = np.minimum(cov[["p10", "p50", "p90"]].to_numpy(), cap)
    served = t["covers"].rename(columns={"meal": "series"})[["date", "series", "covers"]]
    cov = cov.merge(served, on=["date", "series"], how="left")
    lw = served.assign(date=served.date + pd.Timedelta(days=7), baseline=served.covers * 1.1)
    cov = cov.merge(lw[["date", "series", "baseline"]], on=["date", "series"], how="left")

    # --- 第二層：每個 origin 換算成食材用量
    rt, fc, parts = rate_table(t), {}, []
    for o in origins:
        _, p50, gap = usage_forecast(cov[cov.origin == o], fit_rates(rt, o), items, B)
        fc[int(dates.get_indexer([o])[0])] = (p50, gap)
        parts.append(pd.DataFrame(p50, columns=ing.ingredient_id).assign(h=range(1, 8), origin=o)
                     .melt(["h", "origin"], var_name="series", value_name="two_layer"))
    use = pd.concat(parts, ignore_index=True)
    use["date"] = use.origin + pd.to_timedelta(use.h, unit="D")
    up = usage_panel(t)
    use = use.merge(up, on=["series", "date"], how="left")
    use = use.merge(up.assign(date=up.date + pd.Timedelta(days=7), baseline=up.y * 1.1)[["series", "date", "baseline"]],
                    on=["series", "date"], how="left")
    direct = _roll(make_rows(up, t["calendar"]), origins, refit_every, quantiles=(0.5,))
    use = use.merge(direct.rename(columns={"p50": "direct"})[["series", "date", "h", "direct"]],
                    on=["series", "date", "h"], how="left")
    use["cost"] = use.series.map(ing.set_index("ingredient_id").unit_cost)

    c = cov.dropna(subset=["covers"])
    c1, c7, u1 = c[c.h == 1], c[c.h == 7], use[use.h == 1]
    scores = {
        "covers_wape_h1": wape(c1.covers, c1.p50), "covers_wape_h7": wape(c7.covers, c7.p50),
        "covers_wape_all": wape(c.covers, c.p50), "covers_wape_baseline": wape(c1.covers, c1.baseline),
        "coverage": float(((c.covers >= c.p10) & (c.covers <= c.p90)).mean()),
        "coverage_h1": float(((c1.covers >= c1.p10) & (c1.covers <= c1.p90)).mean()),
        "usage_wape_h1": {k: wape(u1.y, u1[k], u1.cost) for k in ("two_layer", "direct", "baseline")},
        "usage_wape_all": {k: wape(use.y, use[k], use.cost) for k in ("two_layer", "direct", "baseline")},
    }
    scores["covers_improvement"] = 1 - scores["covers_wape_h1"] / scores["covers_wape_baseline"]
    return {"covers": cov, "usage": use, "scores": scores, "fc": fc,
            "start": int(dates.get_indexer([origins[0]])[0]) + 1}
