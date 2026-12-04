"""預測模型（日頻率）。

第一層  DailyLGBM     LightGBM 分位數＋CQR 校準，預測未來 7 天每餐來客數 P10/P50/P90（手法沿用 #22）
第二層  fit_rates      每客點餐量／自助吧取用量：近 28 天加權平均 × 氣溫與假日修正
換算    usage_forecast 來客數 × 每客用量 × 配方表 → 食材用量
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .prepare import FEATURES, HORIZON, booked_table, covers_panel, make_rows

QUANTILES = (0.1, 0.5, 0.9)
MEALS = ["午餐", "晚餐"]


class DailyLGBM:
    """全域模型：所有序列、所有預測天數 h 一起訓練（h 是特徵之一），目標 = y / base。"""

    def __init__(self, quantiles=QUANTILES, calib_days: int = 56, n_estimators: int = 300, seed: int = 42):
        self.quantiles, self.calib_days, self.n_estimators, self.seed = quantiles, calib_days, n_estimators, seed
        self.models: dict[float, object] = {}
        self.cqr: dict[int, float] = {}

    def _X(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[self.features].copy()
        X["series"] = pd.Categorical(rows.series, categories=self.cats)
        return X

    def _make(self, q: float):
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=self.n_estimators, learning_rate=0.03,
                                 num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, random_state=self.seed, verbose=-1)

    def fit(self, rows: pd.DataFrame) -> "DailyLGBM":
        tr = rows.dropna(subset=["target"])
        self.features = [c for c in FEATURES if c in tr]
        self.cats = sorted(tr.series.unique())
        X = self._X(tr)
        lo_q, hi_q = min(self.quantiles), max(self.quantiles)
        if hi_q > lo_q:
            # 保形分位數迴歸（CQR）：留最後 calib_days 天校準區間寬度，讓 P10–P90 實際覆蓋約 80%
            cal_m = (tr.date > tr.date.max() - pd.Timedelta(days=self.calib_days)).to_numpy()
            lo = self._make(lo_q).fit(X[~cal_m], tr.target[~cal_m]).predict(X[cal_m])
            hi = self._make(hi_q).fit(X[~cal_m], tr.target[~cal_m]).predict(X[cal_m])
            y, h = tr.target[cal_m].to_numpy(), tr.h[cal_m].to_numpy()
            score = np.maximum(lo - y, y - hi)
            for k in np.unique(h):
                s = score[h == k]
                self.cqr[int(k)] = float(np.quantile(s, min(1.0, (hi_q - lo_q) * (1 + 1 / len(s)))))
        for q in self.quantiles:
            self.models[q] = self._make(q).fit(X, tr.target)
        return self

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.dropna(subset=["base"])
        X = self._X(rows)
        out = rows.copy()
        adj = rows.h.map(self.cqr).fillna(0).to_numpy()
        for q in self.quantiles:
            shift = -adj if q < 0.5 else adj if q > 0.5 else 0
            out[f"p{round(q * 100)}"] = (self.models[q].predict(X) + shift) * rows.base.to_numpy()
        cols = [f"p{round(q * 100)}" for q in self.quantiles]
        out[cols] = np.sort(np.clip(out[cols].to_numpy(float), 0, None), axis=1)
        return out


# ------------------------------------------------------------------ per-cover rates
def rate_table(t: dict) -> pd.DataFrame:
    """每（日, 餐期, 菜品）的每客點餐量 r。菜品用到的食材當天缺料 → r 設缺值（被截斷，不能當需求）。"""
    so = t["inventory_daily"].query("stockout_flag == 1")[["date", "ingredient_id"]].merge(t["bom"], on="ingredient_id")
    so = so[["date", "item_id"]].drop_duplicates().assign(cut=1)
    cal = t["calendar"]
    d = (t["pos_lines"].merge(t["covers"][["date", "meal", "covers"]], on=["date", "meal"])
         .merge(so, on=["date", "item_id"], how="left")
         .merge(cal[["date", "temp_c"]].assign(off=((cal.date.dt.dayofweek >= 5) | (cal.holiday == 1)).astype(float)),
                on="date"))
    d["r"] = (d.qty / d.covers.clip(lower=1)).where(d.cut.isna())
    return d[["date", "meal", "item_id", "r", "temp_c", "off"]]


def fit_rates(rt: pd.DataFrame, origin: pd.Timestamp, lookback: int = 28) -> pd.DataFrame:
    """r ≈ level × (1 + b·(氣溫 − 平均) + c·(假日 − 平均))。

    b、c 用 origin 以前的全部歷史估；level 用近 28 天（越近權重越大）扣掉氣溫與假日效果後的加權平均。
    """
    out = []
    for (meal, item), g in rt[(rt.date <= origin) & rt.r.notna()].groupby(["meal", "item_id"], sort=False):
        t0, o0, m = g.temp_c.mean(), g.off.mean(), g.r.mean()
        X = np.column_stack([np.ones(len(g)), g.temp_c - t0, g.off - o0])
        _, b, c = np.linalg.lstsq(X, g.r.to_numpy() / max(m, 1e-9), rcond=None)[0]
        rec = g[g.date > origin - pd.Timedelta(days=lookback)]
        if len(rec) == 0:
            rec = g.tail(lookback)
        adj = rec.r / np.clip(1 + b * (rec.temp_c - t0) + c * (rec.off - o0), 0.3, 3)
        w = lookback - (origin - rec.date).dt.days.clip(upper=lookback - 1)
        out.append((meal, item, float(np.average(adj, weights=w)), b, c, t0, o0))
    return pd.DataFrame(out, columns=["meal", "item_id", "level", "b", "c", "t0", "o0"])


def usage_forecast(cov: pd.DataFrame, rates: pd.DataFrame, items: pd.DataFrame, B: np.ndarray):
    """cov：某個 origin 的 7 天 × 2 餐來客數預測。回傳（菜品預測長表, 食材 p50[7, 食材], 食材 (p90−p50)[7, 食材]）。"""
    d = cov[["date", "series", "h", "p50", "p90", "temp_fc", "is_off"]].rename(columns={"series": "meal"}) \
        .merge(rates, on="meal")
    rate = d.level * np.clip(1 + d.b * (d.temp_fc - d.t0) + d.c * (d.is_off - d.o0), 0.3, 3)
    d["q50"], d["q90"] = d.p50 * rate, d.p90 * rate
    d = d[["date", "meal", "h", "item_id", "q50", "q90"]]

    def mat(col):  # [7 天, 菜品]，兩餐合計
        return d.pivot_table(index="h", columns="item_id", values=col, aggfunc="sum") \
            .reindex(index=range(1, HORIZON + 1), columns=items.item_id).fillna(0).to_numpy()
    q50, q90 = mat("q50"), mat("q90")
    return d, q50 @ B, (q90 - q50) @ B


def live_forecast(t: dict, cfg: dict, model: DailyLGBM, B: np.ndarray, scenario: dict | None = None):
    """今天（資料最後一天）打烊後，對未來 7 天的預測。

    scenario（假設情境，可只給部分）：{date, meal, party_size, temp_c, promo}
      氣溫、促銷 → 改共變數後重新預測；包場人數 → 已確定會來，直接加在來客數上。
    """
    s = scenario or {}
    cal = t["calendar"].copy()
    day = cal.date == pd.Timestamp(s["date"]) if s else None
    if s.get("temp_c") is not None:
        cal.loc[day, "temp_c"] = s["temp_c"]
    if s.get("promo"):
        cal.loc[day, "promo"] = 1
    panel = covers_panel(t)
    origin = panel.date.max()
    rows = make_rows(panel[panel.date > origin - pd.Timedelta(days=80)], cal, booked_table(t), noise=False)
    cov = model.predict(rows[rows.origin == origin])
    if s.get("party_size"):
        m = (cov.date == pd.Timestamp(s["date"])) & (cov.series == (s.get("meal") or "晚餐"))
        cov.loc[m, ["p10", "p50", "p90"]] += s["party_size"]
        cov.loc[m, "booked_n"] += s["party_size"]
    cap = cov.series.map(cfg["store"]["capacity"]).to_numpy()[:, None]
    cov[["p10", "p50", "p90"]] = np.minimum(cov[["p10", "p50", "p90"]].to_numpy(), cap)  # 座位翻桌上限
    item_fc, p50, gap = usage_forecast(cov, fit_rates(rate_table(t), origin), t["menu_items"], B)
    return cov.sort_values(["date", "series"]).reset_index(drop=True), item_fc, p50, gap
