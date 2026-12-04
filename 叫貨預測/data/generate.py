"""虛擬火鍋店資料產生器（餐飲版）。

    python -m data.generate          # 產生預設店（STORE 環境變數，預設 c01）
    python -m data.generate c01      # 指定一家店；all = stores.yaml 裡全部

讀 data/config_hotpot.yaml 再套上 data/stores.yaml 的店家差異，產出 data/output/<店代號>/ 下 9 張主表＋purchase_orders（叫貨紀錄，算在途量用）的 CSV 與 hotpot.db。
種子固定，同一份設定每次產生的資料完全相同。

來客數 = 基準(星期) × 氣溫 × 天氣 × 假日事件 × 雜訊，受座位翻桌上限截斷，超過的記入 lost_waitlist。
行事曆、國定假日、氣溫與颱風模擬沿用 #22 的 _shared/data/generate.py（複製到 vendor/，未修改）。
"""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from engine.ordering import MEALS, experience_policy, items_sold, simulate  # noqa: E402
from forecast.prepare import STORE, data_dir, load_config, load_stores  # noqa: E402


def _shared22():
    # #27 自己也有 data 套件，不能直接 import data.generate，改用檔案路徑載入 #22 的模組
    p = ROOT / "vendor" / "shared22_generate.py"
    spec = importlib.util.spec_from_file_location("shared22_generate", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ calendar & weather
def build_calendar(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    w = cfg["weather"]
    end = pd.Timestamp(cfg["end_date"]) + pd.Timedelta(days=cfg["forecast_days"])
    cal = _shared22().build_calendar(
        {"start_date": cfg["start_date"], "end_date": str(end.date()), "calendar_extend_days": 0,
         "demand": {"temp_mean": cfg["temp_mean"], "typhoon": {"per_year": w["typhoon_per_year"]}}}, rng)
    n = len(cal)
    month = cal.date.dt.month.to_numpy()

    # 寒流：冬季隨機幾波，每波降溫數天
    winter = np.where(np.isin(month, [11, 12, 1, 2, 3]))[0]
    starts = np.sort(rng.choice(winter, round(w["cold_fronts_per_winter"] * len(winter) / 151), replace=False))
    fronts = [(int(s), int(rng.integers(w["cold_front_days"][0], w["cold_front_days"][1] + 1)),
               float(rng.uniform(*w["cold_front_drop"]))) for s in starts]
    for f in w.get("forced_cold_fronts", []):
        fronts.append((int((pd.Timestamp(f["start"]) - cal.date[0]).days), f["days"], f["drop"]))
    drop = np.zeros(n)
    for s, d, dr in fronts:
        drop[s:s + d] = np.maximum(drop[s:s + d], dr)
    cal["temp_c"] = np.round(cal.temp_c - drop, 1)
    cal["cold_front"] = (drop > 0).astype(int)

    # 雨量：梅雨季機率較高；颱風天豪雨
    wet = rng.random(n) < np.where(np.isin(month, [5, 6]), w["rain_prob_plum"], w["rain_prob"])
    rain = np.where(wet, rng.gamma(0.7, w["rain_mean_mm"] / 0.7, n), 0.0)
    cal["rain_mm"] = np.round(np.where(cal.typhoon_flag == 1, rng.uniform(120, 300, n), rain), 1)

    cal["payday"] = cal.date.dt.day.between(5, 9).astype(int)
    promo = np.zeros(n, dtype=int)
    for s in rng.choice(n - 5, round(cfg["promo"]["per_year"] * n / 365), replace=False):
        promo[s:s + int(rng.integers(cfg["promo"]["days"][0], cfg["promo"]["days"][1] + 1))] = 1
    cal["promo"] = promo
    return cal.drop(columns=["temp_normal", "is_future"])  # weekday 仍是 0=週一，輸出時才 +1


# ------------------------------------------------------------------ covers & reservations
def simulate_covers(cal: pd.DataFrame, cfg: dict, rng: np.random.Generator):
    c, r, pp = cfg["covers"], cfg["reservations"], cfg["private_party"]
    n = len(cal)
    wd = np.where((cal.holiday == 1) & (cal.weekday < 5), 5, cal.weekday)  # 國定假日比照週六
    factor = (np.where(cal.holiday == 1, c["holiday_factor"], 1.0)
              * np.exp(-c["temp_beta"] * (cal.temp_c - cfg["temp_mean"]))
              * np.where(cal.cold_front == 1, c["cold_front"], 1.0)
              * np.where(cal.rain_mm >= cfg["weather"]["heavy_rain_mm"], c["heavy_rain"],
                         np.where(cal.rain_mm >= 5, c["light_rain"], 1.0))
              * np.where(cal.typhoon_flag == 1, c["typhoon"], 1.0)
              * np.where(cal.payday == 1, c["payday"], 1.0)
              * np.where(cal.promo == 1, c["promo"], 1.0)).to_numpy()
    md = cal.date.dt.strftime("%m-%d")
    season = ((md >= pp["season"][0]) | (md <= pp["season"][1])).to_numpy()
    statuses, sp = list(r["status"]), list(r["status"].values())
    sizes, mean_size = np.array(r["party_sizes"]), float(np.dot(r["party_sizes"], r["party_probs"]))
    lead_p = np.exp(-np.arange(r["max_lead_days"] + 1) / r["lead_decay"])
    lead_p /= lead_p.sum()
    s = c["noise_sigma"]
    # Demo 事件（stores.yaml 的 events）：某個星期幾＋餐期從某天起客數打折，給月報盲點分析抓
    event = {m: np.ones(n) for m in MEALS}
    for e in cfg.get("events", []):
        hit = ((cal.date >= pd.Timestamp(e["start"])) & (cal.weekday == e["weekday"] - 1)).to_numpy()
        event[e["meal"]][hit] *= e["factor"]

    cov_rows, res_rows = [], []
    for t in range(n):
        for meal in MEALS:
            lam = c["base"][meal][wd[t]] * factor[t] * event[meal][t] * rng.lognormal(-s * s / 2, s)
            demand = int(rng.poisson(lam))
            k = int(rng.poisson(r["share"] * demand / r["status"]["到店"] / mean_size))
            size = rng.choice(sizes, k, p=r["party_probs"])
            status = rng.choice(statuses, k, p=sp)
            lead = rng.choice(len(lead_p), k, p=lead_p)
            p_party = pp["prob_lunch"] if meal == "午餐" else (pp["prob_season"] if season[t] else pp["prob_other"])
            if rng.random() < p_party:  # 包場
                size = np.append(size, rng.integers(pp["size"][0], pp["size"][1] + 1))
                status = np.append(status, "到店")
                lead = np.append(lead, rng.integers(pp["lead_days"][0], pp["lead_days"][1] + 1))
            arrived = int(size[status == "到店"].sum())
            party = int(size[(status == "到店") & (size >= pp["size"][0])].sum())
            total = max(demand, arrived - party) + party  # 一般客（訂位＋現場）＋包場
            covers = min(total, cfg["store"]["capacity"][meal])
            reserved = min(arrived, covers)
            cov_rows.append((cal.date[t], meal, covers, reserved, covers - reserved, total - covers))
            for j in range(len(size)):
                res_rows.append((cal.date[t] - pd.Timedelta(days=int(lead[j])), cal.date[t], meal, int(size[j]), status[j]))
    covers = pd.DataFrame(cov_rows, columns=["date", "meal", "covers", "reserved", "walk_in", "lost_waitlist"])
    res = pd.DataFrame(res_rows, columns=["created_at", "date", "meal", "party_size", "status"])
    return covers, res


# ------------------------------------------------------------------ orders per item
def item_demand(covers: np.ndarray, cal: pd.DataFrame, items: pd.DataFrame, cfg: dict,
                rng: np.random.Generator) -> np.ndarray:
    """covers[天, 餐期] → 各菜品想點的量 [天, 餐期, 菜品]。點選比例與取用量隨氣溫、假日變。"""
    T = covers.shape[0]
    dev = (cal.temp_c.to_numpy()[:T] - cfg["temp_mean"])
    off = ((cal.weekday.to_numpy()[:T] >= 5) | (cal.holiday.to_numpy()[:T] == 1))
    beta = items.temp_beta.fillna(0).to_numpy()
    qty = np.zeros((T, 2, len(items)))
    groups = {k: np.where(items.type == k)[0] for k in ("鍋底", "主餐", "自助吧")}
    wk = items.weekend.fillna(1).to_numpy()
    for t in range(T):
        tw = np.exp(beta * dev[t])
        for m in range(2):
            c = int(covers[t, m])
            for g, total in (("鍋底", c), ("主餐", int(rng.poisson(c * cfg["mains_per_cover"])))):
                idx = groups[g]
                p = items.share.to_numpy()[idx] * tw[idx]
                qty[t, m, idx] = rng.multinomial(total, p / p.sum())
            idx = groups["自助吧"]
            lam = (c * items.per_cover.to_numpy()[idx] * tw[idx] * np.where(off[t], wk[idx], 1.0)
                   * rng.lognormal(0, cfg["bar_noise_sigma"], len(idx)))
            qty[t, m, idx] = rng.poisson(lam)
    return qty


# ------------------------------------------------------------------ main
def generate(store: str = STORE) -> dict[str, pd.DataFrame]:
    cfg = load_config(store)
    rng = np.random.default_rng(cfg["seed"])
    cal = build_calendar(cfg, rng)
    end = pd.Timestamp(cfg["end_date"])
    T = int((end - cal.date[0]).days) + 1
    dates = cal.date[:T]

    covers_all, res = simulate_covers(cal, cfg, rng)
    covers = covers_all[covers_all.date <= end].reset_index(drop=True)
    # 未來的訂位只留「今天以前已經訂的」，狀態還不知道
    res = res[res.created_at <= end].reset_index(drop=True)
    res.loc[res.date > end, "status"] = "已訂位"
    res = res.sort_values(["created_at", "date", "meal"]).reset_index(drop=True)

    items = pd.DataFrame(cfg["items"])
    ing = pd.DataFrame(cfg["ingredients"])
    sup = pd.DataFrame(cfg["suppliers"])
    bom = pd.DataFrame([{"item_id": it["item_id"], "ingredient_id": k, "qty_per_unit": v}
                        for it in cfg["items"] for k, v in it["bom"].items()])
    B = bom.pivot(index="item_id", columns="ingredient_id", values="qty_per_unit") \
        .reindex(index=items.item_id, columns=ing.ingredient_id).fillna(0).to_numpy()

    qty = item_demand(covers.covers.to_numpy().reshape(T, 2), cal, items, cfg, rng)
    need = qty @ B
    # 歷史叫貨行為 = 店長經驗法（上週同一天 × 1.1）；缺料時菜品停賣、過期報廢
    ing_s = ing.merge(sup[["supplier_id", "lead_time_days", "delivery_weekdays"]], on="supplier_id")
    sim = simulate(need, ing_s, int(cal.weekday[0]),
                   experience_policy(ing_s, need, cfg["ordering"]["experience_factor"]))
    sold = items_sold(qty, sim["fill"], B)

    def long(a: np.ndarray, value: str) -> pd.DataFrame:  # [天, 餐期, 菜品] → 長表
        return pd.DataFrame({"date": np.repeat(dates.to_numpy(), 2 * len(items)),
                             "meal": np.tile(np.repeat(MEALS, len(items)), T),
                             "item_id": np.tile(items.item_id.to_numpy(), 2 * T),
                             value: a.reshape(-1).astype(int)})

    inventory = pd.DataFrame({
        "date": np.repeat(dates.to_numpy(), len(ing)), "ingredient_id": np.tile(ing.ingredient_id.to_numpy(), T),
        "on_hand": sim["on_hand"].reshape(-1).round(3), "received": sim["received"].reshape(-1).round(3),
        "used": sim["used"].reshape(-1).round(3), "wasted": sim["wasted"].reshape(-1).round(3),
        "stockout_flag": (sim["unmet"].reshape(-1) > 1e-9).astype(int)})
    po = pd.DataFrame([{"date": cal.date[t], "ingredient_id": ing.ingredient_id[i], "qty": q,
                        "arrive_date": cal.date[0] + pd.Timedelta(days=a)} for t, i, q, a in sim["orders"]])
    # 最後一天的貨還沒叫：那是工具要給的「今天叫貨建議」
    po = po[po.date < end].sort_values(["date", "ingredient_id"]).reset_index(drop=True)

    calendar = cal.assign(weekday=cal.weekday + 1)  # 1=週一 … 7=週日（與 #22 相同）
    return {
        "calendar": calendar, "covers": covers, "reservations": res,
        "menu_items": items[["item_id", "name", "type", "price"]], "pos_lines": long(sold, "qty"),
        "ingredients": ing, "bom": bom, "suppliers": sup, "inventory_daily": inventory,
        "purchase_orders": po,
        "_truth_item_demand": long(qty, "qty"),  # 隱藏真值：沒被缺料截斷的需求，只給策略回測用
    }


def save(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / "hotpot.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    for name, df in tables.items():
        df = df.copy()
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].dt.strftime("%Y-%m-%d")
            elif df[col].map(lambda v: isinstance(v, list)).any():
                df[col] = df[col].map(str)
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
        df.to_sql(name, con, index=False)
    con.close()


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else STORE
    for store in (load_stores() if arg == "all" else [arg]):
        run(store)


def run(store: str) -> None:
    tables = generate(store)
    save(tables, data_dir(store))
    cov, inv = tables["covers"], tables["inventory_daily"]
    print(f"輸出目錄：{data_dir(store)}")
    for k, v in tables.items():
        print(f"  {k:<22}{len(v):>9,} 列")
    day = cov.groupby("date").covers.sum()
    off = day.index.dayofweek >= 5
    print(f"日均來客：平日 {day[~off].mean():.0f}、週末 {day[off].mean():.0f}；客滿餐期 {(cov.lost_waitlist > 0).mean():.1%}")
    print(f"缺料（86）食材日比例：{inv.stockout_flag.mean():.1%}")


if __name__ == "__main__":
    main()
