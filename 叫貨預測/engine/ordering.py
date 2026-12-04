"""叫貨建議、庫存模擬、經驗法 vs 模型回測。

建議叫貨量 = ⌈ max(0, 覆蓋期間 P50 用量 + k·安全庫存 − 到貨時可用庫存) ÷ 包裝量 ⌉ × 包裝量
  覆蓋期間   這次到貨日 a … 下次到貨日 a2 的前一天（依供應商配送日）
  可用庫存   把現有庫存＋在途量，用先進先出往前推演到 a：扣掉到貨前的用量與過期量
  安全庫存   sqrt(Σ (P90−P50)²)，假設日與日的誤差獨立
  上限       保存期 ≤ 7 天的食材：叫貨後庫存 ≤ 保存期內的預估用量（但不低於覆蓋期間 P50）

日期一律用「第幾天」的整數索引（0 = 資料第一天），星期幾 = (wd0 + t) % 7。
批次 = [最後可用日, 數量]；到貨日 a 的貨可用到 a + 保存天數 − 1，當天打烊報廢。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MEALS = ["午餐", "晚餐"]


def next_delivery(t: int, lead: int, days: list[int], wd0: int) -> int:
    """第 t 天打烊後叫貨，最快哪一天到。"""
    a = t + lead
    while (wd0 + a) % 7 not in days:
        a += 1
    return a


def ingredient_frame(t: dict) -> pd.DataFrame:
    """食材主檔併入供應商的前置天數與配送日。"""
    sup = t["suppliers"].copy()
    sup["delivery_weekdays"] = sup.delivery_weekdays.map(
        lambda v: [int(x) for x in str(v).strip("[]").split(",")] if not isinstance(v, list) else v)
    return t["ingredients"].merge(sup[["supplier_id", "lead_time_days", "delivery_weekdays"]], on="supplier_id")


def bom_matrix(items: pd.DataFrame, ing: pd.DataFrame, bom: pd.DataFrame) -> np.ndarray:
    """[菜品, 食材] 每份用量。"""
    B = bom.pivot(index="item_id", columns="ingredient_id", values="qty_per_unit")
    return B.reindex(index=items.item_id, columns=ing.ingredient_id).fillna(0).to_numpy()


# ------------------------------------------------------------------ order quantity
def order_qty(p50, gap, t: int, a: int, a2: int, batches, transit: dict, k: float,
              shelf: int, pack: float) -> dict:
    """p50[h-1]、gap[h-1]＝第 t+h 天的預估用量與 (P90−P50)。回傳算法拆解。"""
    b = [[e, q] for e, q in batches]
    stock_now = sum(q for _, q in b)
    in_transit = sum(q for d, q in transit.items() if d <= a)
    used_before = expired = 0.0
    for d in range(t + 1, a):  # 推演到貨前每一天
        if d in transit:
            b.append([d + shelf - 1, transit[d]])
        left = p50[d - t - 1]
        for x in b:
            take = min(x[1], left)
            x[1] -= take
            left -= take
        used_before += p50[d - t - 1] - left
        expired += sum(q for e, q in b if e <= d)
        b = [x for x in b if x[0] > d]
    usable = sum(q for _, q in b) + transit.get(a, 0.0)
    demand = float(np.sum(p50[a - t - 1: a2 - t - 1]))
    ss = k * float(np.sqrt(np.sum(np.square(gap[: a2 - t - 1]))))
    raw = max(0.0, demand + ss - usable)
    qty = math.ceil(raw / pack - 1e-9) * pack
    cap = None
    if shelf <= 7:
        cap = max(float(np.sum(p50[a - t - 1: a - t - 1 + shelf])), demand)
        if usable + qty > cap:  # 上限只壓安全庫存，不低於覆蓋期間的基本需求
            base = math.ceil(max(0.0, demand - usable) / pack - 1e-9) * pack
            qty = max(math.floor(max(0.0, cap - usable) / pack + 1e-9) * pack, base)
    return {"order_qty": qty, "arrive": a, "cover_to": a2 - 1, "demand_p50": demand, "safety_stock": ss, "k": k,
            "stock_now": stock_now, "in_transit": in_transit, "used_before_arrival": used_before,
            "expired_before_arrival": expired, "usable_at_arrival": usable, "raw_need": raw,
            "pack_size": pack, "shelf_cap": cap}


def model_policy(fc: dict, k: np.ndarray, ing: pd.DataFrame):
    """fc[t] = (p50[7, 食材], gap[7, 食材])：第 t 天打烊後對 t+1…t+7 的用量預測。"""
    shelf, pack = ing.shelf_life_days.to_numpy(), ing.pack_size.to_numpy()

    def f(t, i, batches, transit, a, a2):
        p50, gap = fc[t]
        return order_qty(p50[:, i], gap[:, i], t, a, a2, batches, transit, k[i], int(shelf[i]), pack[i])["order_qty"]
    return f


def experience_policy(ing: pd.DataFrame, need: np.ndarray, factor: float = 1.1):
    """店長經驗法：補到「上週同一天 × factor」的合計，不看保存期。

    「上週同一天」用的是客人想點的量（含缺料沒賣到的）：店長知道那天 86 掉了，不會因此越叫越少。
    """
    pack = ing.pack_size.to_numpy()
    day = need.sum(1)
    warm = day[:14].mean(0)  # 開店頭一週沒有上週可看

    def f(t, i, batches, transit, a, a2):
        target = factor * sum(day[d - 7, i] if d - 7 >= 0 else warm[i] for d in range(t + 1, a2))
        need = target - sum(q for _, q in batches) - sum(transit.values())
        return math.ceil(need / pack[i] - 1e-9) * pack[i] if need > 0 else 0.0
    return f


# ------------------------------------------------------------------ inventory simulation
def simulate(need: np.ndarray, ing: pd.DataFrame, wd0: int, policy, start: int = 0,
             state: list | None = None) -> dict:
    """need[天, 餐期, 食材]＝想用的量。從 start 模擬到最後一天，每天：到貨 → 午餐 → 晚餐 → 報廢 → 叫貨。

    state：每個食材的期初 (批次, 在途)；沒給就備到第一次到貨為止。
    """
    T, _, n_ing = need.shape
    on_hand, received, used, wasted, unmet = (np.zeros((T, n_ing)) for _ in range(5))
    fill = np.ones(need.shape)
    orders, end_state = [], []
    for i, p in enumerate(ing.itertuples()):
        lead, days, shelf = int(p.lead_time_days), p.delivery_weekdays, int(p.shelf_life_days)
        if state is None:  # 期初庫存：撐到第一次到貨
            a0 = next_delivery(start, lead, days, wd0)
            b, tr = [[max(start + shelf - 1, a0 - 1), 1.1 * need[start:a0, :, i].sum()]], {}
        else:
            b, tr = [list(x) for x in state[i][0]], dict(state[i][1])
        for t in range(start, T):
            got = tr.pop(t, 0.0)
            if got:
                b.append([t + shelf - 1, got])
                received[t, i] = got
            for m in range(2):
                left = n = need[t, m, i]
                for x in b:  # 先進先出
                    take = min(x[1], left)
                    x[1] -= take
                    left -= take
                if left > 1e-9:
                    fill[t, m, i] = (n - left) / n
                    unmet[t, i] += left
                used[t, i] += n - left
            wasted[t, i] = sum(q for e, q in b if e <= t)
            b = [x for x in b if x[0] > t and x[1] > 1e-9]
            on_hand[t, i] = sum(q for _, q in b)
            a, a2 = next_delivery(t, lead, days, wd0), next_delivery(t + 1, lead, days, wd0)
            if a2 > a:  # 今天是趕上 a 到貨的最後叫貨日
                qty = policy(t, i, b, tr, a, a2)
                if qty > 0:
                    tr[a] = tr.get(a, 0.0) + qty
                    orders.append((t, i, qty, a))
        end_state.append((b, tr))
    return {"on_hand": on_hand, "received": received, "used": used, "wasted": wasted, "unmet": unmet,
            "fill": fill, "orders": orders, "state": end_state}


def stock_state(t: dict, ing: pd.DataFrame, dates: pd.DatetimeIndex, asof: int) -> list:
    """由庫存與進貨紀錄還原第 asof 天打烊後的批次與在途量（先進先出 → 剩下的一定是最近到的貨）。"""
    inv = t["inventory_daily"]
    oh = inv[inv.date == dates[asof]].set_index("ingredient_id").on_hand
    po = t["purchase_orders"].assign(o=lambda d: dates.get_indexer(d.date),
                                     a=lambda d: (d.arrive_date - dates[0]).dt.days)
    po = po[po.o <= asof]
    state = []
    for p in ing.itertuples():
        mine = po[po.ingredient_id == p.ingredient_id]
        left, b = float(oh.get(p.ingredient_id, 0)), []
        for r in mine[mine.a <= asof].sort_values("a", ascending=False).itertuples():
            if left <= 1e-9:
                break
            take = min(left, r.qty)
            b.append([int(r.a) + int(p.shelf_life_days) - 1, take])
            left -= take
        if left > 1e-9:  # 進貨紀錄對不上的零頭，當作最舊的一批
            b.append([asof + 1, left])
        tr = mine[mine.a > asof].groupby("a").qty.sum()
        state.append((b[::-1], {int(a): float(q) for a, q in tr.items()}))
    return state


# ------------------------------------------------------------------ policy backtest
def items_sold(qty: np.ndarray, fill: np.ndarray, B: np.ndarray) -> np.ndarray:
    """缺料時菜品停賣（86）：賣出量 = 需求 × 所用食材中最低的供應比例。"""
    ratio = np.ones(qty.shape)
    for j in range(B.shape[0]):
        ratio[:, :, j] = fill[:, :, B[j] > 0].min(axis=2)
    return np.floor(qty * ratio + 1e-9)


def compare_policies(t: dict, cfg: dict, fc: dict, start: int) -> dict:
    """最後幾週用相同的期初庫存與相同的真實需求，比較經驗法與模型叫貨。

    每個類別各自選安全庫存倍數 k：86 次數不高於經驗法的 k 當中報廢金額最低者。
    shortcut: k 是在同一段回測期間挑的（樣本內），上線前應改用更早的一段期間挑 k。
    """
    ing = ingredient_frame(t)
    items = t["menu_items"]
    dates = pd.DatetimeIndex(t["calendar"].date)
    T = int(dates.get_indexer([t["covers"].date.max()])[0]) + 1
    wd0 = dates[0].dayofweek
    B = bom_matrix(items, ing, t["bom"])
    truth = t["_truth_item_demand"]
    qty = (truth.pivot_table(index="date", columns=["meal", "item_id"], values="qty")
           .reindex(index=dates[:T], columns=pd.MultiIndex.from_product([MEALS, items.item_id]))
           .to_numpy().reshape(T, 2, len(items)))
    need = qty @ B
    state = stock_state(t, ing, dates, start - 1)
    cost, cat = ing.unit_cost.to_numpy(), ing.category.to_numpy()
    price = items.price.to_numpy()
    covers = t["covers"][t["covers"].date >= dates[start]].covers.sum()

    def summary(name, r):
        sold = items_sold(qty[start:], r["fill"][start:], B)
        revenue = float((sold * price).sum() + covers * cfg["store"]["bar_fee"])
        waste = float((r["wasted"][start:] * cost).sum())
        return {"policy": name, "waste_amount": waste, "stockouts": int((r["unmet"][start:] > 1e-9).sum()),
                "revenue": revenue, "food_cost_rate": (float((r["used"][start:] * cost).sum()) + waste) / revenue}

    exp = simulate(need, ing, wd0, experience_policy(ing, need, cfg["ordering"]["experience_factor"]), start, state)
    runs = {k: simulate(need, ing, wd0, model_policy(fc, np.full(len(ing), k), ing), start, state)
            for k in cfg["ordering"]["k_grid"]}
    frontier = pd.DataFrame([{**summary("模型法", r), "k": k} for k, r in runs.items()])

    def by_cat(r):  # 每類別的 (86 次數, 報廢金額)
        d = pd.DataFrame({"cat": cat, "so": (r["unmet"][start:] > 1e-9).sum(0), "waste": (r["wasted"][start:] * cost).sum(0)})
        return d.groupby("cat").sum()

    e, k_cat = by_cat(exp), {}
    for c in e.index:
        cand = pd.DataFrame([{"k": k, **by_cat(r).loc[c]} for k, r in runs.items()])
        ok = cand[cand.so <= e.at[c, "so"]]
        k_cat[c] = float((ok.sort_values(["waste", "so"]) if len(ok) else cand.sort_values(["so", "waste"])).k.iloc[0])
    # 食材之間互不影響，所以直接把各類別選中的那次模擬拼起來
    best = {key: np.stack([runs[k_cat[c]][key][..., i] for i, c in enumerate(cat)], axis=-1)
            for key in ("fill", "wasted", "unmet", "used")}
    return {"summary": pd.DataFrame([summary("經驗法", exp), summary("模型法", best)]),
            "frontier": frontier, "k_by_category": k_cat}
