"""資料準備：讀表、餐期×天的來客數序列、客滿補值、已訂位數、共變數與特徵列。

特徵列 = 每個（序列, 日期, h）一列：在 origin = 日期 − h 天打烊後，預測「日期」那天。
所有落後特徵都只用 origin 當天以前的資料，所以整張表可以一次算好，回測時只要依 origin 切。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
STORE = os.environ.get("STORE", "c01")  # 儀表板、pipeline 預設的店；API 每次呼叫可以指定別家


def data_dir(store: str = STORE) -> Path:
    return ROOT / "data" / "output" / store


def output_dir(store: str = STORE) -> Path:
    return ROOT / "output" / store


DATA_DIR = data_dir()
OUTPUT_DIR = output_dir()
HORIZON = 7
DATE_COLS = {"calendar": ["date"], "covers": ["date"], "reservations": ["created_at", "date"],
             "pos_lines": ["date"], "inventory_daily": ["date"], "purchase_orders": ["date", "arrive_date"],
             "_truth_item_demand": ["date"]}
FEATURES = ["h", "dow", "is_off", "holiday", "payday", "promo", "cold_front", "typhoon", "temp_fc", "rain_fc",
            "doy_sin", "doy_cos", "last", "rm7", "lag7", "lag14", "lag21", "lag28", "booked", "booked_ref"]


def load_stores() -> dict[str, dict]:
    with open(ROOT / "data" / "stores.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(store: str = STORE) -> dict:
    """config_hotpot.yaml 套上 stores.yaml 裡這家店的差異（店名、種子、規模）。"""
    with open(ROOT / "data" / "config_hotpot.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    stores = load_stores()
    if store not in stores:
        raise ValueError(f"沒有這家店「{store}」，可用的有：{'、'.join(stores)}")
    ov = stores[store]
    k = float(ov.get("scale", 1.0))
    cfg.update(store_id=store, store_name=ov["store_name"], events=ov.get("events", []), brand=ov.get("brand", ""), city=ov.get("city", ""),
               seed=ov.get("seed", cfg["seed"]))
    cfg["covers"]["base"] = {m: [round(v * k) for v in vals] for m, vals in cfg["covers"]["base"].items()}
    cfg["store"]["seats"] = round(cfg["store"]["seats"] * k)
    cfg["store"]["capacity"] = {m: round(v * k) for m, v in cfg["store"]["capacity"].items()}
    cfg["private_party"]["size"] = [max(10, round(v * min(k, 1.0))) for v in cfg["private_party"]["size"]]
    return cfg


def load_tables(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p, parse_dates=DATE_COLS.get(p.stem, [])) for p in sorted(data_dir.glob("*.csv"))}


def covers_panel(t: dict) -> pd.DataFrame:
    """預測目標 = 實際來客 + 客滿沒排到的人（補回真實需求，避免旺季越預測越少）。"""
    c = t["covers"]
    return pd.DataFrame({"series": c.meal, "date": c.date, "y": c.covers + c.lost_waitlist})


def usage_panel(t: dict) -> pd.DataFrame:
    """食材日用量；缺料（86）那天的用量被截斷，設為缺值不拿來訓練與評分。"""
    inv = t["inventory_daily"]
    return pd.DataFrame({"series": inv.ingredient_id, "date": inv.date,
                         "y": inv.used.where(inv.stockout_flag == 0)})


def booked_table(t: dict) -> pd.DataFrame:
    """領先訊號：用餐日前 h 天為止已經訂位的人數（含之後取消、未到的，因為當下還不知道）。"""
    r = t["reservations"]
    lead = (r.date - r.created_at).dt.days
    parts = [r[lead >= h].groupby(["date", "meal"]).party_size.sum().rename("booked").reset_index().assign(h=h)
             for h in range(1, HORIZON + 1)]
    return pd.concat(parts, ignore_index=True).rename(columns={"meal": "series"})


def make_rows(panel: pd.DataFrame, cal: pd.DataFrame, booked: pd.DataFrame | None = None,
              noise: bool = True) -> pd.DataFrame:
    """panel：[series, date, y]。回傳特徵列；y 之後 7 天也會產生（target 為缺值，預測用）。

    落後特徵都除以 base（origin 前 28 天均值），不同量級的序列可以一起訓練。
    noise：把氣溫、雨量加上隨 h 變大的誤差，模擬氣象預報不準；未來日子的行事曆本身就是預報，不必再加。
    """
    last = panel.date.max()
    out = []
    for s, g in panel.groupby("series", sort=False):
        y = g.set_index("date").y
        y = y.reindex(pd.date_range(y.index.min(), last + pd.Timedelta(days=HORIZON)))
        for h in range(1, HORIZON + 1):
            past = y.shift(h)  # origin 當天以前
            base = past.rolling(28, min_periods=14).mean().clip(lower=0.5)
            f = {"series": s, "date": y.index, "h": h, "y": y.to_numpy(), "base": base.to_numpy(),
                 "last": (past / base).to_numpy(), "rm7": (past.rolling(7, min_periods=3).mean() / base).to_numpy()}
            for k in (7, 14, 21, 28):
                f[f"lag{k}"] = (y.shift(k) / base).to_numpy()
            out.append(pd.DataFrame(f))
    rows = pd.concat(out, ignore_index=True)
    rows["origin"] = rows.date - pd.to_timedelta(rows.h, unit="D")
    rows["target"] = rows.y / rows.base

    c = cal.reset_index(drop=True)
    c["ci"] = c.index
    c["dow"] = c.date.dt.dayofweek
    c["is_off"] = ((c.dow >= 5) | (c.holiday == 1)).astype(int)
    doy = c.date.dt.dayofyear
    c["doy_sin"], c["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    rows = rows.merge(c[["date", "ci", "dow", "is_off", "holiday", "payday", "promo", "cold_front",
                         "typhoon_flag", "temp_c", "rain_mm", "doy_sin", "doy_cos"]], on="date")
    z = np.random.default_rng(7).normal(size=(len(c), HORIZON, 2)) if noise else np.zeros((len(c), HORIZON, 2))
    zi = z[rows.ci.to_numpy(), rows.h.to_numpy() - 1]
    rows["temp_fc"] = rows.temp_c + 0.4 * rows.h * zi[:, 0]
    rows["rain_fc"] = rows.rain_mm * np.exp(0.15 * rows.h * zi[:, 1])
    rows["typhoon"] = np.where(rows.h <= 3, rows.typhoon_flag, 0)  # 颱風只有前 3 天預報得到

    if booked is not None:
        rows = rows.merge(booked, on=["series", "date", "h"], how="left")
        ref = booked.assign(date=booked.date + pd.Timedelta(days=7)).rename(columns={"booked": "booked_ref"})
        rows = rows.merge(ref, on=["series", "date", "h"], how="left")  # 上週同一天、同樣提前天數的訂位數
        rows["booked_n"] = rows.booked.fillna(0)
        rows["booked_ref_n"] = rows.booked_ref.fillna(0)
        rows["booked"], rows["booked_ref"] = rows.booked_n / rows.base, rows.booked_ref_n / rows.base
    return rows.drop(columns=["ci", "typhoon_flag"])
