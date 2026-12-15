#!/usr/bin/env python3
"""
Paper-trading swing bot for Binance spot (long-only, NO real orders, NO API key).

Each run: download closed candles -> manage open trades -> look for new entries
-> save state.json / trades.csv / status.md -> send Telegram alerts (optional).
"""
import csv
import json
import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests

# ------------------------------ SETTINGS ------------------------------
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"]
INTERVAL = "1h"            # 1h or 4h recommended for swing trading
START_BALANCE = 1000.0     # virtual USDT
RISK_PCT = 0.01            # risk 1% of equity per trade
MAX_OPEN = 3               # max simultaneous trades
FEE = 0.001                # 0.1% per side (Binance spot)
SL_ATR = 1.5               # stop-loss = entry - 1.5 * ATR
RR = 2.0                   # take-profit = 2 x risk
TRAIL_ATR = 2.0            # trailing stop distance (starts after +1R)
MACD_RECENT = 6            # MACD cross must be within last N candles
STOCH_RECENT = 4           # Stoch cross must be within last N candles
MIN_VOTES = 2              # of (MACD, Stoch, PriceAction) needed, plus Ichimoku
HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]
STATE_FILE, TRADES_FILE, STATUS_FILE = "state.json", "trades.csv", "status.md"
# ----------------------------------------------------------------------


def fetch(symbol, limit=500):
    err = None
    for host in HOSTS:
        try:
            r = requests.get(
                f"{host}/api/v3/klines",
                params={"symbol": symbol, "interval": INTERVAL, "limit": limit},
                timeout=20,
            )
            r.raise_for_status()
            cols = ["open_time", "open", "high", "low", "close", "volume",
                    "close_time", "qv", "n", "tb", "tq", "ig"]
            df = pd.DataFrame(r.json(), columns=cols)
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = df[c].astype(float)
            df["close_time"] = df["close_time"].astype("int64")
            df = df[df["close_time"] < int(time.time() * 1000)]  # closed only
            return df.reset_index(drop=True)
        except Exception as e:  # try next host
            err = e
    raise RuntimeError(f"fetch failed for {symbol}: {err}")


def add_indicators(df):
    h, l, c = df["high"], df["low"], df["close"]

    # MACD (12, 26, 9)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    df["macd"], df["macd_sig"] = macd, sig

    # Stochastic (14, 3, 3)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    k = (100 * (c - ll) / (hh - ll)).rolling(3).mean()
    d = k.rolling(3).mean()
    df["k"], df["d"] = k, d

    # Ichimoku (9, 26, 52); spans already shifted forward = cloud at this candle
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    df["tenkan"], df["kijun"] = tenkan, kijun
    df["cloud_top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)

    # ATR (14)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # --- Signals ---
    ichi_ok = (c > df["cloud_top"]) & (tenkan > kijun)

    macd_up = ((macd > sig) & (macd.shift(1) <= sig.shift(1))).astype(int)
    macd_ok = (macd > sig) & (macd_up.rolling(MACD_RECENT).max() == 1)

    st_up = ((k > d) & (k.shift(1) <= d.shift(1))).astype(int)
    stoch_ok = (k > d) & (k < 80) & (st_up.rolling(STOCH_RECENT).max() == 1)

    breakout = c > h.shift(1).rolling(20).max()
    higher_low = l.rolling(5).min() > l.shift(5).rolling(5).min()
    higher_high = h.rolling(5).max() > h.shift(5).rolling(5).max()
    pa_ok = breakout | (higher_low & higher_high)

    votes = macd_ok.astype(int) + stoch_ok.astype(int) + pa_ok.astype(int)
    df["long_signal"] = ichi_ok & (votes >= MIN_VOTES)
    df["trend_exit"] = (c < kijun) & (macd < sig)
    return df


# ------------------------------ STATE ------------------------------
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"balance": START_BALANCE, "positions": {}, "last_ts": {}, "last_price": {}}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def log_trade(row):
    new = not os.path.exists(TRADES_FILE)
    with open(TRADES_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["symbol", "entry_time", "exit_time", "entry", "exit",
                        "qty", "pnl_usdt", "pnl_pct", "reason"])
        w.writerow(row)


def ts_str(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


# ------------------------------ TRADING ------------------------------
def equity(state):
    total = state["balance"]
    for s, p in state["positions"].items():
        total += p["qty"] * state["last_price"].get(s, p["entry"])
    return total


def close_position(state, symbol, price, reason, row, events):
    p = state["positions"].pop(symbol)
    proceeds = p["qty"] * price * (1 - FEE)
    state["balance"] += proceeds
    pnl = proceeds - p["cost"]
    pct = pnl / p["cost"] * 100
    log_trade([symbol, p["entry_time"], ts_str(row["close_time"]), round(p["entry"], 6),
               round(price, 6), round(p["qty"], 8), round(pnl, 2), round(pct, 2), reason])
    events.append(f"{'✅' if pnl > 0 else '❌'} EXIT {symbol} [{reason}] @ {price:.4f} | "
                  f"PnL {pnl:+.2f} USDT ({pct:+.2f}%)")


def manage(state, symbol, row, events):
    p = state["positions"][symbol]
    if row["low"] <= p["sl"]:
        reason = "SL" if p["sl"] < p["entry"] else "TRAIL"
        close_position(state, symbol, min(p["sl"], row["open"]), reason, row, events)
    elif row["high"] >= p["tp"]:
        close_position(state, symbol, p["tp"], "TP", row, events)
    elif row["trend_exit"]:
        close_position(state, symbol, row["close"], "TREND", row, events)
    elif row["high"] >= p["entry"] + p["risk"]:  # +1R reached -> trail
        p["sl"] = max(p["sl"], row["high"] - TRAIL_ATR * row["atr"])


def try_entry(state, symbol, row, events):
    if symbol in state["positions"] or len(state["positions"]) >= MAX_OPEN:
        return
    entry = row["close"]
    risk = SL_ATR * row["atr"]
    if risk <= 0 or pd.isna(risk):
        return
    eq = equity(state)
    qty = (eq * RISK_PCT) / risk
    qty = min(qty, (eq / MAX_OPEN) / entry, state["balance"] / (entry * (1 + FEE)))
    if qty * entry < 10:  # Binance min notional
        return
    cost = qty * entry * (1 + FEE)
    state["balance"] -= cost
    state["positions"][symbol] = {
        "entry": entry, "qty": qty, "cost": cost, "risk": risk,
        "sl": entry - risk, "tp": entry + RR * risk,
        "entry_time": ts_str(row["close_time"]),
    }
    events.append(f"🟢 BUY {symbol} @ {entry:.4f} | qty {qty:.6f} | "
                  f"SL {entry - risk:.4f} | TP {entry + RR * risk:.4f}")


def process(state, symbol, events):
    df = add_indicators(fetch(symbol))
    state["last_price"][symbol] = float(df["close"].iloc[-1])
    last_ts = state["last_ts"].get(symbol)
    if last_ts is None:  # first run: evaluate only the latest closed candle
        last_ts = int(df["close_time"].iloc[-2])
    for i in df.index[df["close_time"] > last_ts]:
        row = df.loc[i]
        if symbol in state["positions"]:
            manage(state, symbol, row, events)
        if symbol not in state["positions"] and bool(row["long_signal"]):
            try_entry(state, symbol, row, events)
    state["last_ts"][symbol] = int(df["close_time"].iloc[-1])


# ------------------------------ OUTPUT ------------------------------
def write_status(state):
    eq = equity(state)
    lines = [
        "# Paper Trading Status",
        f"_Updated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC_", "",
        f"- Equity: **{eq:.2f} USDT** ({(eq / START_BALANCE - 1) * 100:+.2f}%)",
        f"- Cash: {state['balance']:.2f} USDT", "", "## Open trades",
    ]
    if not state["positions"]:
        lines.append("None")
    for s, p in state["positions"].items():
        px = state["last_price"].get(s, p["entry"])
        lines.append(f"- {s}: entry {p['entry']:.4f}, now {px:.4f}, SL {p['sl']:.4f}, "
                     f"TP {p['tp']:.4f}, unrealised {(px / p['entry'] - 1) * 100:+.2f}%")
    if os.path.exists(TRADES_FILE):
        t = pd.read_csv(TRADES_FILE)
        if len(t):
            lines += ["", "## Closed trades",
                      f"- Count: {len(t)} | Win rate: {(t['pnl_usdt'] > 0).mean() * 100:.0f}% "
                      f"| Net PnL: {t['pnl_usdt'].sum():+.2f} USDT"]
    with open(STATUS_FILE, "w") as f:
        f.write("\n".join(lines) + "\n")


def telegram(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=15)
    except Exception as e:
        print("telegram error:", e)


def main():
    state, events = load_state(), []
    for s in SYMBOLS:
        try:
            process(state, s, events)
        except Exception as e:
            print(f"{s}: {e}")
    save_state(state)
    write_status(state)
    for e in events:
        print(e)
    if events:
        telegram("\n".join(events) + f"\n\nEquity: {equity(state):.2f} USDT")
    print(f"Equity {equity(state):.2f} | open: {list(state['positions'])}")


if __name__ == "__main__":
    main()
