"""虛擬批發公司資料產生器（階段2 共用資料集）

用法（在 _shared 目錄）：
    python -m data.generate                 # 使用 data/config.yaml
    python -m data.generate --config x.yaml # 換一份設定產生其他產業版本

產出 data/output/ 下 6 張主表 CSV（+ suppliers.csv）與 wholesale.db（SQLite）。
固定亂數種子，同一份 config 每次產生的資料完全相同。

需求模型（每 SKU 每日，乘法）：
    D_t = base · trend_t · weekday_t · season_t · event_t · (P_t / P_0)^ε · noise_t
再經過庫存模擬（斷貨時需求被截斷）後，把實際出貨量拆給各客戶成為訂單明細。
"""
from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent

# 台灣國定假日（放假日）與節日（以實際日期設定；2025 起恢復教師節、光復節、行憲紀念日）
HOLIDAYS = [
    # 2024
    "2024-01-01", "2024-02-08", "2024-02-09", "2024-02-10", "2024-02-11", "2024-02-12",
    "2024-02-13", "2024-02-14", "2024-02-28", "2024-04-04", "2024-04-05", "2024-05-01",
    "2024-06-10", "2024-09-17", "2024-10-10",
    "2025-01-01", "2025-01-25", "2025-01-26", "2025-01-27", "2025-01-28", "2025-01-29",
    "2025-01-30", "2025-01-31", "2025-02-01", "2025-02-02", "2025-02-28", "2025-04-03",
    "2025-04-04", "2025-05-01", "2025-05-30", "2025-05-31", "2025-09-29", "2025-10-06",
    "2025-10-10", "2025-10-24", "2025-12-25",
    "2026-01-01", "2026-02-14", "2026-02-15", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-02-21", "2026-02-22", "2026-02-27", "2026-04-03",
    "2026-04-06", "2026-05-01", "2026-06-19", "2026-09-25", "2026-09-28", "2026-10-09",
    "2026-10-26", "2026-12-25",
    # 2027（行政院公告前為推估）
    "2027-01-01", "2027-02-05", "2027-02-06", "2027-02-07", "2027-02-08", "2027-02-09",
    "2027-02-10", "2027-03-01", "2027-04-05", "2027-05-01", "2027-06-09", "2027-09-15",
    "2027-09-28", "2027-10-11", "2027-10-25", "2027-12-24",
]
FESTIVALS = {  # 節日當天
    "2024-02-09": "除夕", "2024-02-10": "春節", "2024-06-10": "端午", "2024-09-17": "中秋",
    "2027-02-05": "除夕", "2027-02-06": "春節", "2027-06-09": "端午", "2027-09-15": "中秋",
    "2025-01-28": "除夕", "2025-01-29": "春節", "2025-05-31": "端午", "2025-10-06": "中秋",
    "2026-02-16": "除夕", "2026-02-17": "春節", "2026-06-19": "端午", "2026-09-25": "中秋",
}
NEWYEAR_EVES = ["2025-01-28", "2026-02-16"]
DUMPLING = ["2025-05-31", "2026-06-19"]
MOONCAKE = ["2025-10-06", "2026-09-25"]


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------ calendar
def build_calendar(cfg: dict, rng: np.random.Generator, simulate_typhoon: bool = True) -> pd.DataFrame:
    start = pd.Timestamp(cfg["start_date"])
    end = pd.Timestamp(cfg["end_date"])
    dates = pd.date_range(start, end + pd.Timedelta(days=cfg["calendar_extend_days"]))
    cal = pd.DataFrame({"date": dates})
    cal["weekday"] = cal.date.dt.day_of_week  # 0=週一
    cal["holiday"] = cal.date.dt.strftime("%Y-%m-%d").isin(HOLIDAYS).astype(int)
    cal["festival"] = cal.date.dt.strftime("%Y-%m-%d").map(FESTIVALS).fillna("")

    # 氣溫：台灣北部常年值（1 月約 16°C、7 月約 30°C）＋天氣雜訊（AR(1)）
    doy = cal.date.dt.day_of_year.to_numpy()
    normal = cfg["demand"]["temp_mean"] + 7.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    ar = np.zeros(len(cal))
    eps = rng.normal(0, 1.2, len(cal))
    for i in range(1, len(cal)):
        ar[i] = 0.7 * ar[i - 1] + eps[i]
    cal["temp_c"] = np.round(normal + ar, 1)
    cal["temp_normal"] = np.round(normal, 1)

    # 颱風：每年 7–10 月隨機 n 次，每次 1–2 天（未來期間不預知颱風）
    typhoon = np.zeros(len(cal), dtype=int)
    tcfg = cfg["demand"]["typhoon"]
    for year in sorted(set(cal.date.dt.year)) if simulate_typhoon else []:
        lo, hi = pd.Timestamp(f"{year}-07-01"), min(pd.Timestamp(f"{year}-10-15"), end)
        if hi <= lo:
            continue
        span = (hi - lo).days
        for _ in range(tcfg["per_year"]):
            d0 = lo + pd.Timedelta(days=int(rng.integers(0, span)))
            for k in range(int(rng.integers(1, 3))):
                idx = np.where(cal.date == d0 + pd.Timedelta(days=k))[0]
                typhoon[idx] = 1
    cal["typhoon_flag"] = typhoon
    cal["is_future"] = (cal.date > end).astype(int)
    # 未來期間氣溫用常年值（實務上用氣象局長期預報替代）
    cal.loc[cal.is_future == 1, "temp_c"] = cal.loc[cal.is_future == 1, "temp_normal"]
    return cal


def make_calendar(start: str, end: str, extend_days: int = 62, temp_mean: float = 23.5) -> pd.DataFrame:
    """給企客資料用的行事曆：國定假日、節日、氣溫常年值；不模擬颱風（未知就填 0）。"""
    cfg = {"start_date": str(pd.Timestamp(start).date()), "end_date": str(pd.Timestamp(end).date()),
           "calendar_extend_days": extend_days,
           "demand": {"temp_mean": temp_mean, "typhoon": {"per_year": 0}}}
    cal = build_calendar(cfg, np.random.default_rng(0), simulate_typhoon=False)
    cal["temp_c"] = cal["temp_normal"]  # 沒有實際氣溫資料時用常年值
    cal = cal.drop(columns="temp_normal")
    cal["weekday"] = cal.weekday + 1
    return cal


def window_ramp(dates: pd.Series, anchors: list[str], pre_days: int, peak: float) -> np.ndarray:
    """節日前 pre_days 天線性爬升到 peak（節日前一天最高），其餘為 1。"""
    f = np.ones(len(dates))
    for a in anchors:
        a = pd.Timestamp(a)
        delta = (a - dates).dt.days.to_numpy()  # 距離節日天數
        mask = (delta >= 1) & (delta <= pre_days)
        f[mask] *= 1 + (peak - 1) * (1 - (delta[mask] - 1) / pre_days)
    return f


def event_factors(cal: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    dcfg = cfg["demand"]
    fest = dcfg["festival"]
    dates = cal.date
    out: dict[str, np.ndarray] = {}
    ny = fest["newyear"]
    f = window_ramp(dates, NEWYEAR_EVES, ny["pre_days"], ny["peak"])
    for eve in NEWYEAR_EVES:  # 年後一週需求偏低（消化庫存）
        delta = (dates - pd.Timestamp(eve)).dt.days.to_numpy()
        f[(delta >= 7) & (delta < 7 + ny["post_days"])] *= ny["post"]
    out["newyear"] = f
    out["newyear_general"] = window_ramp(dates, NEWYEAR_EVES, ny["pre_days"], 1.15)
    out["cleaning"] = window_ramp(dates, NEWYEAR_EVES, fest["cleaning"]["pre_days"], fest["cleaning"]["peak"])
    out["bbq"] = window_ramp(dates, MOONCAKE, fest["bbq"]["pre_days"], fest["bbq"]["peak"])
    out["dumpling"] = window_ramp(dates, DUMPLING, fest["dumpling"]["pre_days"], fest["dumpling"]["peak"])

    # 颱風：前 pre_days 天搶貨，颱風當天需求大減
    tcfg = dcfg["typhoon"]
    ty = cal.typhoon_flag.to_numpy()
    pre = np.zeros(len(cal), dtype=bool)
    starts = np.where((ty == 1) & (np.r_[0, ty[:-1]] == 0))[0]
    for s in starts:
        pre[max(0, s - tcfg["pre_days"]):s] = True
    out["typhoon_pre"] = np.where(pre, tcfg["pre_boost"], 1.0)
    out["typhoon_day"] = np.where(ty == 1, tcfg["during"], 1.0)

    # 季節：夏季吃氣溫；冬季火鍋料依氣溫偏冷程度加成
    temp = cal.temp_c.to_numpy()
    out["summer"] = np.exp(0.04 * (temp - dcfg["temp_mean"]))
    cold = np.clip((dcfg["temp_mean"] - temp) / 7.0, 0, 1.3)
    out["hotpot"] = 1 + (dcfg["hotpot_peak"] - 1) * cold
    return out


# ------------------------------------------------------------------ prices
def build_price_paths(cfg, products, n_days, dates, rng):
    """回傳 list_price[d, s]、unit_cost[d, s]、promo_depth[d, s] 與價格事件紀錄。"""
    pcfg = cfg["pricing"]
    S = len(products)
    lst = np.tile(products.list_price.to_numpy(float), (n_days, 1))
    cost = np.tile(products.unit_cost.to_numpy(float), (n_days, 1))
    promo = np.zeros((n_days, S))
    events = []
    sup_of = products.supplier_id.to_numpy()

    # 供應商漲價：成本當天上調，牌價延遲 lag 天跟進
    lag = pcfg["hike_pass_through_lag_days"]
    for sup in cfg["suppliers"]:
        for _ in range(sup["price_hikes"]):
            d = int(rng.integers(60, n_days - 45))
            pct = rng.uniform(*pcfg["hike_pct"])
            cols = np.where(sup_of == sup["supplier_id"])[0]
            cost[d:, cols] *= 1 + pct
            lst[d + lag:, cols] *= 1 + pct
            events.append({"date": dates[d], "type": "供應商漲價", "target": sup["supplier_id"],
                           "pct": round(pct, 4)})

    # 業務不定期微調牌價（均值回歸：每次重設相對基準價的偏離，不會一路漂移）
    for s in range(S):
        d = int(rng.integers(*pcfg["adjust_every_days"]))
        dev = 0.0
        while d < n_days:
            pct = rng.uniform(*pcfg["adjust_pct"])
            lst[d:, s] *= (1 + pct) / (1 + dev)
            dev = pct
            events.append({"date": dates[d], "type": "牌價調整", "target": products.sku.iloc[s],
                           "pct": round(pct, 4)})
            d += int(rng.integers(*pcfg["adjust_every_days"]))

    # 各類別促銷檔期
    for cat in products.category.unique():
        cols = np.where(products.category.to_numpy() == cat)[0]
        d = int(rng.integers(10, 40))
        while d < n_days:
            length = int(rng.integers(pcfg["promo_len_days"][0], pcfg["promo_len_days"][1] + 1))
            k = int(rng.integers(pcfg["promo_skus_per_event"][0], pcfg["promo_skus_per_event"][1] + 1))
            for s in rng.choice(cols, size=min(k, len(cols)), replace=False):
                depth = float(rng.choice(pcfg["promo_depths"]))
                promo[d:d + length, s] = depth
                events.append({"date": dates[d], "type": "促銷檔期", "target": products.sku.iloc[s],
                               "pct": -depth})
            d += int(rng.integers(*pcfg["promo_every_days"]))

    return np.round(lst), np.round(cost), promo, pd.DataFrame(events)


# ------------------------------------------------------------------ main
def generate(config_path: Path) -> dict[str, pd.DataFrame]:
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg["seed"])

    cal_full = build_calendar(cfg, rng)
    cal = cal_full[cal_full.is_future == 0].reset_index(drop=True)
    dates = cal.date
    T = len(cal)

    # --- products / suppliers
    products = pd.DataFrame(cfg["products"])
    sup = pd.DataFrame(cfg["suppliers"])
    products = products.merge(sup[["supplier_id", "lead_time_days"]], on="supplier_id", how="left")
    cats = cfg["categories"]
    products["elasticity_true"] = products.category.map(lambda c: cats[c]["elasticity"])
    S = len(products)

    # --- prices
    lst, cost, promo, price_events = build_price_paths(cfg, products, T, dates, rng)
    p0 = products.list_price.to_numpy(float)
    eff_price = lst * (1 - promo)

    # --- demand
    dcfg = cfg["demand"]
    ev = event_factors(cal, cfg)
    wk = np.array(dcfg["weekday_factor"])[cal.weekday.to_numpy()]
    hol = np.where(cal.holiday.to_numpy() == 1, dcfg["holiday_factor"], 1.0)
    years = (dates - dates.iloc[0]).dt.days.to_numpy() / 365.25

    D = np.zeros((T, S))
    for s, p in products.iterrows():
        tags = set(p.tags or [])
        f = p.base * (1 + p.growth) ** years * wk * hol
        f = f * ev["typhoon_day"] * ev["newyear_general"]
        for tag in ("newyear", "cleaning", "bbq", "dumpling", "summer", "hotpot"):
            if tag in tags:
                f = f * ev[tag]
        if "typhoon" in tags:
            f = f * ev["typhoon_pre"]
        f = f * (eff_price[:, s] / p0[s]) ** p.elasticity_true
        f = f * np.where(promo[:, s] > 0, dcfg["promo_uplift"], 1.0)
        f = f * rng.lognormal(-dcfg["noise_sigma"] ** 2 / 2, dcfg["noise_sigma"], T)
        D[:, s] = f
    demand = rng.poisson(D).astype(float)

    # 異常大單
    anomaly = rng.random((T, S)) < dcfg["anomaly_rate"]
    extra = np.where(anomaly, np.round(D * rng.uniform(*dcfg["anomaly_mult"], (T, S))), 0)
    demand_total = demand + extra

    # --- 庫存模擬（歷史進貨行為：每週一依近 28 天日均銷量補到上限）
    icfg = cfg["inventory_policy"]
    on_hand_rec = np.zeros((T, S))
    sales = np.zeros((T, S))
    stockout = np.zeros((T, S), dtype=int)
    pos = []
    for s, p in products.iterrows():
        L = int(p.lead_time_days)
        on_hand = icfg["initial_cover_days"] * p.base
        arrivals: dict[int, float] = {}
        pipeline: list[tuple[int, float]] = []
        for t in range(T):
            got = arrivals.pop(t, 0.0)
            on_hand += got
            pipeline = [(a, q) for a, q in pipeline if a > t]
            d = demand_total[t, s]
            sold = min(on_hand, d)
            if d > on_hand and d > 0:
                stockout[t, s] = 1
            on_hand -= sold
            sales[t, s] = sold
            on_hand_rec[t, s] = on_hand
            if cal.weekday.iloc[t] == icfg["review_weekday"]:
                hist = sales[max(0, t - 27):t + 1, s]
                avg = hist.mean() if t >= 27 else p.base
                target = avg * (L + 7) * icfg["cover_factor"]
                position = on_hand + sum(q for _, q in pipeline)
                if position < target:
                    q = math.ceil((target - position) / p.moq) * p.moq
                    delay = int(rng.integers(*icfg["delay_days"])) if rng.random() < icfg["delay_prob"] else 0
                    received = q / 2 if rng.random() < icfg["supplier_shortage_prob"] else q
                    received = math.floor(received / p.moq) * p.moq or p.moq
                    arr = t + L + delay
                    if arr < T:
                        arrivals[arr] = arrivals.get(arr, 0.0) + received
                    pipeline.append((arr, received))
                    pos.append({
                        "date": dates.iloc[t], "sku": p.sku, "qty": int(q),
                        "received_qty": int(received), "unit_cost": cost[t, s],
                        "supplier_id": p.supplier_id,
                        "arrive_date": dates.iloc[0] + pd.Timedelta(days=arr),
                        "delayed": int(delay > 0), "short_shipped": int(received < q),
                    })

    # --- customers
    ccfg = cfg["customers"]
    ch_names = list(ccfg["channels"].keys())
    ch_share = np.array([ccfg["channels"][c]["share"] for c in ch_names])
    n_c = ccfg["count"]
    counts = np.floor(ch_share * n_c).astype(int)
    counts[0] += n_c - counts.sum()
    channels = np.repeat(ch_names, counts)
    tiers = rng.choice(list(ccfg["tiers"].keys()), size=n_c, p=list(ccfg["tiers"].values()))
    prefix = {"餐廳": ["好味", "阿明", "金園", "小廚", "福記", "鮮味", "老街", "樂食"],
              "超市": ["家樂", "全聯", "美廉", "大潤", "好鄰"],
              "便利商店": ["日日", "便捷", "轉角", "晨光", "星點"],
              "團膳": ["健康", "安心", "營養", "福利", "員工"]}
    suffix = {"餐廳": "餐廳", "超市": "超市", "便利商店": "便利店", "團膳": "團膳"}
    # config 可自訂各通路的名稱前綴/後綴（例如便利商店版的門市名稱）
    prefix.update(ccfg.get("name_prefix", {}))
    suffix.update(ccfg.get("name_suffix", {}))
    for ch in ch_names:
        prefix.setdefault(ch, ["第一", "第二", "第三", "第四", "第五"])
        suffix.setdefault(ch, ch)
    regions = ccfg["regions"]
    rows = []
    for i in range(n_c):
        ch = channels[i]
        size = rng.uniform(*ccfg["channels"][ch]["size"])
        if tiers[i] == "A":
            size *= 1.5
        region = regions[int(rng.integers(len(regions)))]
        rows.append({
            "customer_id": f"C{i + 1:03d}",
            "name": f"{region}{prefix[ch][int(rng.integers(len(prefix[ch])))]}{suffix[ch]}{i + 1:02d}號",
            "channel": ch, "tier": tiers[i], "region": region,
            "credit_limit": ccfg["credit_limit_by_tier"][tiers[i]],
            "size": size,
        })
    customers = pd.DataFrame(rows)

    # 客戶 × SKU 偏好權重；約 25% 組合不往來
    W = np.zeros((n_c, S))
    for i, c in customers.iterrows():
        aff = ccfg["channels"][c.channel]["affinity"]
        for s, p in products.iterrows():
            W[i, s] = c["size"] * aff[p.category] * rng.lognormal(0, 0.5)
    W[rng.random((n_c, S)) < 0.25] = 0
    for s in range(S):  # 每個 SKU 至少 8 家客戶
        if (W[:, s] > 0).sum() < 8:
            W[rng.choice(n_c, 8, replace=False), s] = 1.0

    # 叫貨日：每家客戶固定幾個星期幾下單
    order_days = np.zeros((n_c, 7), dtype=bool)
    for i, c in customers.iterrows():
        chc = ccfg["channels"][c.channel]
        allowed = np.arange(5) if chc["weekend_closed"] else np.arange(7)
        prob = np.array([1.2, 1, 1, 1, 1.2, 0.7, 0.3])[allowed]
        k = min(chc["order_days_per_week"], len(allowed))
        order_days[i, rng.choice(allowed, k, replace=False, p=prob / prob.sum())] = True

    tier_disc = customers.tier.map(ccfg["tier_discount"]).to_numpy()
    cust_ids = customers.customer_id.to_numpy()
    lines = []
    for t in range(T):
        wd = cal.weekday.iloc[t]
        active = order_days[:, wd].copy()
        if cal.holiday.iloc[t] == 1:
            active &= rng.random(n_c) < 0.3
        for s in range(S):
            qty_total = int(sales[t, s])
            if qty_total <= 0:
                continue
            w = W[:, s] * active
            if w.sum() == 0:
                w = W[:, s].copy()
            alloc = np.zeros(n_c, dtype=int)
            if anomaly[t, s] and extra[t, s] > 0:  # 異常大單集中給一家大客戶
                big = rng.choice(n_c, p=w / w.sum())
                share = int(round(qty_total * extra[t, s] / demand_total[t, s]))
                alloc[big] += share
                qty_total -= share
            alloc += rng.multinomial(qty_total, w / w.sum())
            for i in np.nonzero(alloc)[0]:
                lines.append((t, i, s, alloc[i]))

    L_ = np.array(lines)
    t_idx, c_idx, s_idx, q = L_[:, 0], L_[:, 1], L_[:, 2], L_[:, 3]
    list_at = lst[t_idx, s_idx]
    unit_price = np.round(eff_price[t_idx, s_idx] * (1 - tier_disc[c_idx]), 1)
    orders = pd.DataFrame({
        "date": dates.to_numpy()[t_idx],
        "customer_id": cust_ids[c_idx],
        "sku": products.sku.to_numpy()[s_idx],
        "qty": q.astype(int),
        "list_price": list_at,
        "unit_price": unit_price,
        "discount": np.round(1 - unit_price / list_at, 4),
        "promo_flag": (promo[t_idx, s_idx] > 0).astype(int),
    })
    orders.insert(0, "order_id", "SO" + orders.date.dt.strftime("%y%m%d") + "-" + orders.customer_id.str[1:])
    orders = orders.sort_values(["date", "order_id", "sku"]).reset_index(drop=True)

    po = pd.DataFrame(pos).sort_values(["date", "sku"]).reset_index(drop=True)
    po.insert(0, "po_id", [f"PO{i + 1:05d}" for i in range(len(po))])

    inventory = pd.DataFrame({
        "date": np.repeat(dates.to_numpy(), S),
        "sku": np.tile(products.sku.to_numpy(), T),
        "on_hand": on_hand_rec.reshape(-1).astype(int),
        "stockout_flag": stockout.reshape(-1),
    })

    # 產品主檔：以期末（最新）成本與牌價呈現，並保留期初值供驗證
    products_out = products.assign(
        unit_cost_initial=products.unit_cost, list_price_initial=products.list_price,
        unit_cost=cost[-1], list_price=lst[-1],
    )[["sku", "name", "category", "unit", "unit_cost", "list_price", "shelf_life_days", "moq",
       "lead_time_days", "supplier_id", "unit_cost_initial", "list_price_initial", "elasticity_true"]]

    customers_out = customers.drop(columns="size")
    calendar_out = cal_full.drop(columns="temp_normal")
    calendar_out["weekday"] = calendar_out.weekday + 1  # 1=週一 … 7=週日

    # 隱藏真值（僅供方法驗證，模型不得使用）
    truth = pd.DataFrame({
        "date": np.repeat(dates.to_numpy(), S),
        "sku": np.tile(products.sku.to_numpy(), T),
        "true_demand": demand_total.reshape(-1).astype(int),
        "effective_price": eff_price.reshape(-1),
        "anomaly_flag": anomaly.reshape(-1).astype(int),
    })

    return {
        "products": products_out, "customers": customers_out, "orders": orders,
        "purchase_orders": po, "inventory": inventory, "calendar": calendar_out,
        "suppliers": sup, "_truth_daily_demand": truth, "_price_events": price_events,
    }


def save(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "wholesale.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    for name, df in tables.items():
        df = df.copy()
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].dt.strftime("%Y-%m-%d")
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
        df.to_sql(name, con, index=False)
    con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    tables = generate(cfg_path)
    out = HERE / cfg.get("output_dir", "output")
    save(tables, out)

    inv = tables["inventory"]
    print(f"輸出目錄：{out}")
    for k, v in tables.items():
        print(f"  {k:<22}{len(v):>9,} 列")
    print(f"斷貨日比例：{inv.stockout_flag.mean():.1%}")


if __name__ == "__main__":
    main()
