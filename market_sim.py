import os, random, heapq, json
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional
from collections import deque, defaultdict
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec 

def ensure_run_dir(base="output"):
    os.makedirs(base, exist_ok=True)
    nums = []
    for name in os.listdir(base):
        p = os.path.join(base, name)
        if os.path.isdir(p) and name.startswith("output_"):
            try:
                nums.append(int(name.split("_", 1)[1]))
            except Exception:
                pass
    run_idx = (max(nums) + 1) if nums else 1
    run_dir = os.path.join(base, f"output_{run_idx}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir, run_idx

initial_price_cents = random.randint(200, 50_000)

CFG = {
    "initial_price_cents": initial_price_cents,
    "n_traders": 1000,
    "events_per_step": 18, 
    "maker_prob": 0.000, 
    "band_pct": 0.01, 
    "max_eff_band": 0.006, 
    "cancel_prob": 0.003,
    "min_qty": 1,
    "max_qty": 100000,
    "ttl_minutes": 120,
    "cap_per_level": 80,

    "vol_alpha": 0.05, 
    "vol_target": 0.00030, 
    "vol_strength": 0.92,
    "vol_scale": 1.05,

    "seed_levels_per_min": 6,
    "seed_band_pct": 0.008,
    "seed_qty_min": 1,
    "seed_qty_max": 6,

    "year": 2025,
    "start_hour": 6,
    "end_hour": 19,
    "substeps": 3,
}

@dataclass
class Order:
    side: int 
    price: int 
    qty: int
    minute_stamp: int

class PriceLevels:
    def __init__(self, is_bid: bool):
        self.is_bid = is_bid
        self.levels: Dict[int, Deque[Order]] = defaultdict(deque)
        self.heap: List[int] = []
        self.in_heap: set = set()

    def best_price(self) -> Optional[int]:
        while self.heap:
            key = self.heap[0]
            price = -key if self.is_bid else key
            q = self.levels.get(price)
            if q:
                return price
            heapq.heappop(self.heap)
            self.in_heap.discard(key)
        return None

    def _push(self, price: int):
        key = -price if self.is_bid else price
        if key not in self.in_heap:
            heapq.heappush(self.heap, key)
            self.in_heap.add(key)

    def add(self, order: Order, cap: int):
        q = self.levels[order.price]
        q.append(order)
        while len(q) > cap:
            q.popleft()
        self._push(order.price)

    def peek(self, price: int) -> Optional[Order]:
        q = self.levels.get(price)
        return q[0] if q else None

    def pop(self, price: int) -> Optional[Order]:
        q = self.levels.get(price)
        if not q: return None
        o = q.popleft()
        if not q: del self.levels[price]
        return o

    def cancel_one(self, price: int) -> Optional[Order]:
        q = self.levels.get(price)
        if q:
            o = q.popleft()
            if not q: del self.levels[price]
            return o
        return None

    def expire(self, cutoff_minute: int) -> int:
        removed = 0
        for p in list(self.levels.keys()):
            q = self.levels[p]
            while q and q[0].minute_stamp < cutoff_minute:
                q.popleft(); removed += 1
            if not q: del self.levels[p]
        return removed

class OrderBook:
    def __init__(self, initial_price_cents: int, ttl_minutes: int, cap_per_level: int):
        self.bids = PriceLevels(True)
        self.asks = PriceLevels(False)
        self.last = initial_price_cents
        self.ttl = ttl_minutes
        self.cap = cap_per_level

    def add_limit(self, side: int, price: int, qty: int, minute_stamp: int):
        o = Order(side, price, qty, minute_stamp)
        (self.bids if side == +1 else self.asks).add(o, self.cap)

    def best_bid(self): return self.bids.best_price()
    def best_ask(self): return self.asks.best_price()

    def match_one_level_then_rest(self, side: int, qty: int, minute_stamp: int):
        if side == +1:     # buy hits best ask
            best = self.best_ask()
            if best is None:
                self.add_limit(+1, max(1, self.last - 1), qty, minute_stamp); return
            while qty > 0:
                head = self.asks.peek(best)
                if head is None: break
                fill = min(qty, head.qty)
                qty -= fill; head.qty -= fill
                self.last = best
                if head.qty == 0: self.asks.pop(best)
                else: break
            if qty > 0: self.add_limit(+1, best, qty, minute_stamp)
        else:             # sell hits best bid
            best = self.best_bid()
            if best is None:
                self.add_limit(-1, self.last + 1, qty, minute_stamp); return
            while qty > 0:
                head = self.bids.peek(best)
                if head is None: break
                fill = min(qty, head.qty)
                qty -= fill; head.qty -= fill
                self.last = best
                if head.qty == 0: self.bids.pop(best)
                else: break
            if qty > 0: self.add_limit(-1, best, qty, minute_stamp)

    def cancel_pass(self, prob: float):
        for side in (self.bids, self.asks):
            for p in list(side.levels.keys()):
                if random.random() < prob:
                    side.cancel_one(p)

    def expire_old(self, current_minute: int):
        cutoff = current_minute - self.ttl
        self.bids.expire(cutoff); self.asks.expire(cutoff)

@dataclass
class Trader:
    id: int
    maker_prob: float
    band_pct: float
    min_qty: int
    max_qty: int

    def place(self, book: OrderBook, minute_stamp: int,
              vol_adj: float, target: float, strength: float, cfg):
        side = +1 if random.random() < 0.5 else -1
        base = book.last
        widened = self.band_pct * (1.0 + cfg["vol_scale"] * vol_adj)
        ratio = target / max(vol_adj, 1e-9)
        ratio = max(0.5, min(1.5, ratio))
        scale = (1.0 - strength) + strength * ratio
        eff_band = min(widened * scale, cfg["max_eff_band"])

        r = 1.0 + random.uniform(-eff_band, +eff_band)
        price = max(1, int(round(base * r)))
        qty = random.randint(self.min_qty, self.max_qty)

        if random.random() < self.maker_prob:
            book.add_limit(side, price, qty, minute_stamp)
        else:
            book.match_one_level_then_rest(side, qty, minute_stamp)

def seed_liquidity(book: OrderBook, minute_stamp: int, cfg):
    L = cfg["seed_levels_per_min"]
    base = book.last; band = cfg["seed_band_pct"]
    for _ in range(L):
        side = +1 if random.random() < 0.5 else -1
        r = 1.0 + random.uniform(-band, +band)
        price = max(1, int(round(base * r)))
        qty = random.randint(cfg["seed_qty_min"], cfg["seed_qty_max"])
        book.add_limit(side, price, qty, minute_stamp)

class MarketSim:
    def __init__(self, cfg):
        self.cfg = cfg
        self.book = OrderBook(cfg["initial_price_cents"], cfg["ttl_minutes"], cfg["cap_per_level"])
        self.traders = [Trader(i, cfg["maker_prob"], cfg["band_pct"], cfg["min_qty"], cfg["max_qty"])
                        for i in range(cfg["n_traders"])]
        self.ewm_abs_ret = 0.0
        self.prev_price = self.book.last

    def step_minute(self, minute_stamp: int):
        self.book.expire_old(minute_stamp)
        seed_liquidity(self.book, minute_stamp, self.cfg)

        for _ in range(self.cfg["substeps"]):
            k = np.random.poisson(self.cfg["events_per_step"])
            for _ in range(k):
                random.choice(self.traders).place(
                    self.book, minute_stamp,
                    vol_adj=self.ewm_abs_ret, target=self.cfg["vol_target"],
                    strength=self.cfg["vol_strength"], cfg=self.cfg
                )
            self.book.cancel_pass(self.cfg["cancel_prob"])

        prev = self.prev_price; curr = self.book.last
        if prev > 0 and curr > 0:
            a = self.cfg["vol_alpha"]
            ret = abs(np.log(curr) - np.log(prev))
            self.ewm_abs_ret = (1 - a) * self.ewm_abs_ret + a * ret
        self.prev_price = curr

    def run_year_minutes(self) -> pd.DataFrame:
        year = self.cfg["year"]
        start_date = datetime(year, 1, 1)
        end_date = datetime(year, 12, 31)
        minute_records = []
        minute_stamp = 0

        n_days = (end_date - start_date).days + 1
        for d in range(n_days):
            day = start_date + timedelta(days=d)
            start_dt = day.replace(hour=self.cfg["start_hour"], minute=0, second=0, microsecond=0)
            end_dt = day.replace(hour=self.cfg["end_hour"], minute=0, second=0, microsecond=0)
            minutes = int((end_dt - start_dt).total_seconds() // 60)

            t = start_dt
            for _ in range(minutes):
                o = self.book.last; hi = o; lo = o
                self.step_minute(minute_stamp)
                c = self.book.last; hi = max(hi, c); lo = min(lo, c)
                minute_records.append({"datetime": t, "open": o, "high": hi, "low": lo, "close": c})
                minute_stamp += 1; t += timedelta(minutes=1)

        return pd.DataFrame(minute_records).set_index("datetime")

def plot_candles(df_cents: pd.DataFrame, title: str, filepath: str, labels: list):
    """
    Draws candlesticks EXACTLY as before, and adds a volume subplot underneath.
    If a 'volume' column exists, it's used; otherwise a proxy is derived from the candle range.
    """
    # --- Prepare price arrays in dollars (unchanged candlestick math) ---
    df = df_cents.copy()
    price_df = df[["open", "high", "low", "close"]].astype(float) / 100.0

    x = np.arange(len(price_df))
    o = price_df["open"].values
    h = price_df["high"].values
    l = price_df["low"].values
    c = price_df["close"].values

    # --- Two-row layout: top=candles, bottom=volume ---
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(12, 5.5))
    gs = GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)
    ax = fig.add_subplot(gs[0, 0])              # candlesticks
    axv = fig.add_subplot(gs[1, 0], sharex=ax)  # volume

    # ===== Candlesticks (IDENTICAL wick/body logic) =====
    ax.ticklabel_format(useOffset=False, style='plain', axis='y')
    # Wicks
    for xi, hi, lo in zip(x, h, l):
        ax.vlines(xi, lo, hi)
    # Bodies
    width = 0.6
    for xi, oi, ci in zip(x, o, c):
        lower = min(oi, ci)
        height = abs(ci - oi) or 0.001  # avoid zero-height invisibility
        ax.add_patch(Rectangle((xi - width/2, lower), width, height, fill=False))

    ax.set_title(title)
    ax.set_ylabel("Price (USD)")
    y_min = float(np.min(l))
    y_max = float(np.max(h))
    margin = max(0.05 * (y_max - y_min), 0.25)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_xlim(-0.5, len(price_df) - 0.5)
    ax.grid(True, axis='y', linestyle=':')

    # X ticks on the volume axis; keep top clean
    step = max(1, len(price_df) // 8)
    ticks = x[::step]
    ticklabels = [labels[i] for i in ticks]
    axv.set_xticks(ticks)
    axv.set_xticklabels(ticklabels)

    # ===== Volume subplot =====
    if "volume" in df.columns:
        vol = df["volume"].astype(float).values
    else:
        # Proxy volume: intrabar range in CENTS (always ≥ 0)
        vol = (df_cents["high"].astype(float) - df_cents["low"].astype(float)).values
        vol = np.maximum(vol, 0.0)

    axv.bar(x, vol, width=0.6, align="center")
    axv.set_ylabel("Volume")
    axv.grid(True, axis='y', linestyle=':')

    # Hide x labels on candle axis
    for label in ax.get_xticklabels():
        label.set_visible(False)

    plt.tight_layout()
    plt.savefig(filepath)
    plt.close(fig)

def labels_from_index(idx, fmt): return [pd.Timestamp(ts).strftime(fmt) for ts in idx]

def main():
    run_dir, run_idx = ensure_run_dir("output")
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump({"run_index": run_idx, "initial_price": round(CFG["initial_price_cents"]/100.0, 2)}, f, indent=2)

    sim = MarketSim(CFG)
    minute_df = sim.run_year_minutes()

    daily = minute_df.resample("1D", label="left", closed="left").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    year_df  = daily.resample("2D", label="left", closed="left").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    month_df = minute_df.loc[daily.index[-30]:].resample("4H", label="left", closed="left").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    week_df  = minute_df.loc[daily.index[-7]:].resample("1H", label="left", closed="left").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()
    last_day = daily.index[-1].date()
    day_df   = minute_df[minute_df.index.date == last_day].resample("5T", label="left", closed="left").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()

    plot_candles(year_df,  f"Year (2D) – 2025",                 os.path.join(run_dir, "year_chart.png"),  labels_from_index(year_df.index,  "%Y-%m-%d"))
    plot_candles(month_df, f"Month (4H) – End {month_df.index[-1].strftime('%Y-%m-%d')}", os.path.join(run_dir, "month_chart.png"), labels_from_index(month_df.index, "%m-%d %H:%M"))
    plot_candles(week_df,  f"Week (1H) – End {week_df.index[-1].strftime('%Y-%m-%d')}",  os.path.join(run_dir, "week_chart.png"),  labels_from_index(week_df.index,  "%m-%d %H:%M"))
    plot_candles(day_df,   f"Day (5m, {last_day}) 06:00–19:00", os.path.join(run_dir, "day_chart.png"),   labels_from_index(day_df.index,   "%H:%M"))

    (year_df/100.0).to_csv(os.path.join(run_dir, "year_2d_ohlc.csv"))
    (month_df/100.0).to_csv(os.path.join(run_dir, "month_4h_ohlc.csv"))
    (week_df/100.0).to_csv(os.path.join(run_dir, "week_1h_ohlc.csv"))
    (day_df/100.0).to_csv(os.path.join(run_dir, "day_5m_ohlc.csv"))
    print(f"Saved run {run_idx} to {run_dir}")

if __name__ == "__main__":
    main()
