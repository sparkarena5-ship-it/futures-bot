import csv
import json
import os
import threading
import time
from datetime import datetime

import ccxt
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request

TIMEFRAME = "15m"
POSITION_MARGIN = 200.0
LEVERAGE = 20
NOTIONAL = POSITION_MARGIN * LEVERAGE
MAINT_MARGIN_BUFFER = 0.005
TP_DOLLARS = 30.0
SL_DOLLARS = -10.0
TRAIL_START = 25.0
TRAIL_LOCK = 22.0
MAX_OPEN_TRADES = 5
LOGS_ROOT_DIR = "strategy_logs"
STATE_FILE = "bot_state.json"

STRATEGY_COINS = {
    "Supertrend + ADX": ["AVAX/USDT", "SOL/USDT", "SUI/USDT", "ETH/USDT", "BTC/USDT"],
    "VWAP + Volume": ["AVAX/USDT", "ETH/USDT", "SUI/USDT", "LINK/USDT"],
    "ADX + DI Crossover": ["LINK/USDT", "SOL/USDT", "SUI/USDT"],
    "11 Fibonacci Pullback": ["ETH/USDT"],
}

TRADE_CSV_COLUMNS = [
    "timestamp", "mode", "strategy", "coin", "side",
    "entry_price", "liq_price", "exit_price", "peak_pnl",
    "trail_active", "pnl_dollars", "reason",
]

SVG_LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
  <rect x="4" y="4" width="56" height="56" rx="12" fill="#111827" stroke="#38bdf8" stroke-width="3"/>
  <polyline points="13,44 25,32 35,37 51,19" fill="none" stroke="#22c55e" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
  <polygon points="51,19 42,20 49,28" fill="#22c55e"/>
  <circle cx="13" cy="44" r="4.5" fill="#38bdf8"/>
</svg>"""


def safe_slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_") or "strategy"


def estimate_liq_price(entry_price: float, side: str, leverage: float = LEVERAGE) -> float:
    move_ratio = max(0.001, (1.0 / leverage) - MAINT_MARGIN_BUFFER)
    if side == "LONG":
        return max(0.0, entry_price * (1.0 - move_ratio))
    return entry_price * (1.0 + move_ratio)


def is_price_liquidated(side: str, mark_price: float, liq_price: float, pnl: float) -> bool:
    if pnl <= -POSITION_MARGIN:
        return True
    return (mark_price <= liq_price) if side == "LONG" else (mark_price >= liq_price)


class StrategyLogManager:
    def __init__(self, base_dir: str = LOGS_ROOT_DIR):
        self.base_dir = base_dir
        self.lock = threading.Lock()
        os.makedirs(self.base_dir, exist_ok=True)

    def ensure_strategy_dir(self, strategy_name: str) -> str:
        s_dir = os.path.join(self.base_dir, safe_slug(strategy_name))
        os.makedirs(s_dir, exist_ok=True)
        return s_dir

    def write_event(self, strategy_name: str, message: str):
        slug = safe_slug(strategy_name)
        s_dir = self.ensure_strategy_dir(strategy_name)
        path = os.path.join(s_dir, f"{slug}_events.log")
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{strategy_name}] {message}\n"
        with self.lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)

    def record_trade(self, strategy_name, mode, coin, side, entry_price, liq_price, exit_price, peak_pnl, trail_active, pnl_dollars, reason):
        slug = safe_slug(strategy_name)
        s_dir = self.ensure_strategy_dir(strategy_name)
        csv_path = os.path.join(s_dir, f"{slug}_trades.csv")
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode, "strategy": strategy_name, "coin": coin, "side": side,
            "entry_price": f"{entry_price:.6f}", "liq_price": f"{liq_price:.6f}",
            "exit_price": f"{exit_price:.6f}", "peak_pnl": f"{peak_pnl:+.2f}",
            "trail_active": str(trail_active), "pnl_dollars": f"{pnl_dollars:+.2f}", "reason": reason,
        }
        with self.lock:
            exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=TRADE_CSV_COLUMNS)
                if not exists:
                    w.writeheader()
                w.writerow(row)


def resolve_symbol(exchange: ccxt.Exchange, raw_symbol: str) -> str:
    if not getattr(exchange, "markets", None):
        exchange.load_markets()
    cleaned = raw_symbol.strip().upper()
    if "/" not in cleaned:
        cleaned = f"{cleaned}/USDT"
    if cleaned in exchange.markets:
        return cleaned
    if cleaned.endswith("/USDT") and f"{cleaned}:USDT" in exchange.markets:
        return f"{cleaned}:USDT"
    raise ValueError(f"Symbol not found: {raw_symbol}")


def compute_supertrend_adx(df: pd.DataFrame, atr_period=10, multiplier=3.0, adx_period=14) -> pd.DataFrame:
    out = df.copy()
    h, l, c = out["high"].astype(float), out["low"].astype(float), out["close"].astype(float)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_period, adjust=False).mean()
    hl2 = (h + l) / 2.0
    ub, lb = (hl2 + multiplier * atr).copy(), (hl2 - multiplier * atr).copy()
    st = pd.Series(index=out.index, dtype=float)
    d = pd.Series(index=out.index, dtype=int)
    for i in range(len(out)):
        if i == 0:
            d.iloc[i], st.iloc[i] = 1, lb.iloc[i]
            continue
        ub.iloc[i] = ub.iloc[i] if (ub.iloc[i] < ub.iloc[i - 1] or c.iloc[i - 1] > ub.iloc[i - 1]) else ub.iloc[i - 1]
        lb.iloc[i] = lb.iloc[i] if (lb.iloc[i] > lb.iloc[i - 1] or c.iloc[i - 1] < lb.iloc[i - 1]) else lb.iloc[i - 1]
        d.iloc[i] = (-1 if c.iloc[i] < lb.iloc[i] else 1) if d.iloc[i - 1] == 1 else (1 if c.iloc[i] > ub.iloc[i] else -1)
        st.iloc[i] = lb.iloc[i] if d.iloc[i] == 1 else ub.iloc[i]
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_a = tr.ewm(alpha=1.0 / adx_period, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=out.index).ewm(alpha=1.0 / adx_period, adjust=False).mean() / atr_a
    mdi = 100.0 * pd.Series(mdm, index=out.index).ewm(alpha=1.0 / adx_period, adjust=False).mean() / atr_a
    dx = (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0)
    out["supertrend"], out["st_dir"], out["adx"] = st, d, dx.ewm(alpha=1.0 / adx_period, adjust=False).mean()
    return out


def compute_vwap_volume(df: pd.DataFrame, vol_period=20, vol_mult=1.2) -> pd.DataFrame:
    out = df.copy()
    h, l, c, v = out["high"].astype(float), out["low"].astype(float), out["close"].astype(float), out["volume"].astype(float)
    tp = (h + l + c) / 3.0
    day_key = pd.to_datetime(out["dt"]).dt.strftime("%Y-%m-%d") if "dt" in out.columns else pd.Series("all", index=out.index)
    vwap = ((tp * v).groupby(day_key).cumsum() / v.groupby(day_key).cumsum().replace(0, np.nan)).ffill().fillna(c)
    vol_ratio = (v / v.rolling(vol_period, min_periods=1).mean().replace(0, np.nan)).fillna(0.0)
    vol_ok = vol_ratio >= vol_mult
    out["vwap"] = vwap
    out["vwap_bias"] = np.where(c > vwap, 1, np.where(c < vwap, -1, 0))
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok
    out["signal_dir"] = np.where((c > vwap) & vol_ok, 1, np.where((c < vwap) & vol_ok, -1, 0))
    return out


def compute_adx_di_crossover(df: pd.DataFrame, period=14, adx_min=20.0) -> pd.DataFrame:
    out = df.copy()
    h, l, c = out["high"].astype(float), out["low"].astype(float), out["close"].astype(float)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdi = 100.0 * pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=out.index).ewm(alpha=1.0 / period, adjust=False).mean() / tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0, np.nan)
    mdi = 100.0 * pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=out.index).ewm(alpha=1.0 / period, adjust=False).mean() / tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0, np.nan)
    adx = (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    adx_ok = adx >= adx_min
    out["plus_di"], out["minus_di"], out["adx"] = pdi.fillna(0.0), mdi.fillna(0.0), adx.fillna(0.0)
    out["signal_dir"] = np.where((pdi.shift(1) <= mdi.shift(1)) & (pdi > mdi) & adx_ok, 1, np.where((mdi.shift(1) <= pdi.shift(1)) & (mdi > pdi) & adx_ok, -1, 0))
    return out


def compute_fibonacci_pullback(df: pd.DataFrame, lookback=30, trend_ema_period=50) -> pd.DataFrame:
    out = df.copy()
    h, l, c = out["high"].astype(float), out["low"].astype(float), out["close"].astype(float)
    ema = c.ewm(span=trend_ema_period, adjust=False).mean()
    sh, sl = h.rolling(lookback, min_periods=5).max(), l.rolling(lookback, min_periods=5).min()
    span = (sh - sl).replace(0, np.nan)
    f382u, f500u, f618u = sh - 0.382 * span, sh - 0.500 * span, sh - 0.618 * span
    f382d, f500d, f618d = sl + 0.382 * span, sl + 0.500 * span, sl + 0.618 * span
    up_z = (l <= f382u) & (c >= f618u)
    dn_z = (h >= f382d) & (c <= f618d)
    out["ema"] = ema.fillna(c)
    out["fib_618"] = pd.Series(np.where(c > ema, f618u, f618d), index=out.index).ffill().fillna(c)
    out["trend_dir"] = np.where(c > ema, 1, np.where(c < ema, -1, 0))
    out["signal_dir"] = np.where((c > ema) & (up_z | up_z.shift(1).fillna(False)) & (c > f500u), 1, np.where((c < ema) & (dn_z | dn_z.shift(1).fillna(False)) & (c < f500d), -1, 0))
    return out


class FuturesBotEngine:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)
        self.state_path = os.path.join(base_dir, STATE_FILE)
        self.log_manager = StrategyLogManager(os.path.join(base_dir, LOGS_ROOT_DIR))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.running = False
        self.dry_run = True
        self.worker_thread = None
        self.exchanges = [
            ("binanceusdm", ccxt.binanceusdm({"enableRateLimit": True, "timeout": 10000, "options": {"defaultType": "future"}})),
            ("bybit", ccxt.bybit({"enableRateLimit": True, "timeout": 10000, "options": {"defaultType": "linear"}})),
            ("okx", ccxt.okx({"enableRateLimit": True, "timeout": 10000, "options": {"defaultType": "swap"}})),
        ]
        self.active_exchange_name = None
        self.loaded_exchanges = set()
        self.strategy_names = list(STRATEGY_COINS.keys())
        self.selected_strategy = self.strategy_names[0]
        self.strategy_states = {
            s: {
                "name": s, "coins": list(cs),
                "scanner_rows": {c: {"price": "-", "indicator": "-", "filter": "-", "signal": "NONE", "status": "IDLE", "updated": "-", "prev_dir": None} for c in cs},
                "open_positions": {}, "closed_trades": [], "realized_pnl": 0.0, "unrealized_pnl": 0.0, "liquidated_count": 0, "log_lines": [],
            }
            for s, cs in STRATEGY_COINS.items()
        }
        self._load_state()
        for s in self.strategy_names:
            self.append_log("Ready. Click Start to run scanner.", s)

    def _load_state(self):
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("selected_strategy") in self.strategy_states:
                self.selected_strategy = data["selected_strategy"]
            self.dry_run = bool(data.get("dry_run", True))
            for s, sd in data.get("strategies", {}).items():
                if s in self.strategy_states:
                    st = self.strategy_states[s]
                    st["open_positions"] = sd.get("open_positions", {})
                    st["closed_trades"] = sd.get("closed_trades", [])[-200:]
                    st["realized_pnl"] = float(sd.get("realized_pnl", 0.0))
                    st["liquidated_count"] = int(sd.get("liquidated_count", 0))
        except Exception:
            pass

    def _save_state_locked(self):
        payload = {
            "selected_strategy": self.selected_strategy,
            "dry_run": self.dry_run,
            "strategies": {
                s: {
                    "open_positions": st["open_positions"],
                    "closed_trades": st["closed_trades"][-200:],
                    "realized_pnl": st["realized_pnl"],
                    "liquidated_count": st["liquidated_count"],
                }
                for s, st in self.strategy_states.items()
            },
        }
        tmp = f"{self.state_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.state_path)

    def append_log(self, msg: str, strategy: str = None):
        strat = strategy or self.selected_strategy
        try:
            self.log_manager.write_event(strat, msg)
        except Exception:
            pass
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        with self.lock:
            st = self.strategy_states.get(strat)
            if st is not None:
                st["log_lines"].append(line)
                st["log_lines"] = st["log_lines"][-300:]

    def start(self):
        with self.lock:
            if self.running:
                return {"ok": True, "running": True}
            self.running = True
            self.stop_event.clear()
        for s in self.strategy_names:
            self.append_log("Bot started.", s)
        self.worker_thread = threading.Thread(target=self._bot_loop, daemon=True)
        self.worker_thread.start()
        return {"ok": True, "running": True}

    def stop(self):
        with self.lock:
            if not self.running:
                return {"ok": True, "running": False}
            self.stop_event.set()
            self.running = False
            self._save_state_locked()
        for s in self.strategy_names:
            self.append_log("Bot stopped.", s)
        return {"ok": True, "running": False}

    def set_strategy(self, s: str):
        with self.lock:
            if s not in self.strategy_states:
                return {"ok": False}
            self.selected_strategy = s
            self._save_state_locked()
        return {"ok": True, "strategy": s}

    def set_dry_run(self, v: bool):
        with self.lock:
            self.dry_run = bool(v)
            self._save_state_locked()
        return {"ok": True, "dry_run": self.dry_run}

    def close_trade(self, coin: str, strat: str = None):
        with self.lock:
            s = strat or self.selected_strategy
            st = self.strategy_states.get(s)
            if not st or coin not in st["open_positions"]:
                return {"ok": False}
            pos = st["open_positions"].pop(coin)
            self._close_locked(st, coin, pos, float(pos["current_price"]), float(pos["live_pnl"]), "Manual Close")
            self._save_state_locked()
        return {"ok": True}

    def _pnl(self, pos: dict, price: float) -> float:
        e = float(pos["entry"])
        return NOTIONAL * (((price - e) / e) if pos["side"] == "LONG" else ((e - price) / e))

    def _close_locked(self, st: dict, coin: str, pos: dict, exit_p: float, pnl: float, reason: str):
        if reason.startswith("LIQUIDATED"):
            st["liquidated_count"] += 1
            pnl = max(pnl, -POSITION_MARGIN)
        st["realized_pnl"] += pnl
        liq_p = float(pos.get("liq_price", estimate_liq_price(float(pos["entry"]), pos["side"])))
        st["closed_trades"].append({"time": datetime.now().strftime("%H:%M:%S"), "coin": coin, "side": pos["side"], "entry": float(pos["entry"]), "liq_price": liq_p, "exit": float(exit_p), "pnl": float(pnl), "reason": reason})
        self.log_manager.record_trade(st["name"], "PAPER" if self.dry_run else "LIVE", coin, pos["side"], float(pos["entry"]), liq_p, float(exit_p), float(pos.get("peak_pnl", pnl)), bool(pos.get("trail_active", False)), float(pnl), reason)

    def _eval_coin(self, strat: str, coin: str, df_raw: pd.DataFrame):
        if strat == "Supertrend + ADX":
            latest = compute_supertrend_adx(df_raw).iloc[-1]
            p, d, adx = float(latest["close"]), int(latest["st_dir"]), float(latest["adx"])
            ok = adx >= 20.0
            sig = "NONE"
            with self.lock:
                prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
                if prev is not None and d != prev and ok:
                    sig = "LONG" if d == 1 else "SHORT"
                self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = d
            return p, sig, {"price": f"{p:.4f}", "indicator": f"ST {float(latest['supertrend']):.4f} ({'UP' if d == 1 else 'DN'})", "filter": f"ADX {adx:.1f} ({'PASS' if ok else 'LOW'})"}
        if strat == "VWAP + Volume":
            latest = compute_vwap_volume(df_raw).iloc[-1]
            p, vr, ok, sd = float(latest["close"]), float(latest["vol_ratio"]), bool(latest["vol_ok"]), int(latest["signal_dir"])
            sig = "NONE"
            with self.lock:
                prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
                if sd == 1 and prev != 1:
                    sig = "LONG"
                elif sd == -1 and prev != -1:
                    sig = "SHORT"
                self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = sd
            return p, sig, {"price": f"{p:.4f}", "indicator": f"VWAP {float(latest['vwap']):.4f}", "filter": f"Vol {vr:.2f}x ({'PASS' if ok else 'LOW'})"}
        if strat == "ADX + DI Crossover":
            latest = compute_adx_di_crossover(df_raw).iloc[-1]
            p, pdi, mdi, adx, sd = float(latest["close"]), float(latest["plus_di"]), float(latest["minus_di"]), float(latest["adx"]), int(latest["signal_dir"])
            sig = "NONE"
            with self.lock:
                prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
                if sd == 1 and prev != 1:
                    sig = "LONG"
                elif sd == -1 and prev != -1:
                    sig = "SHORT"
                self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = sd
            return p, sig, {"price": f"{p:.4f}", "indicator": f"+DI {pdi:.1f} / -DI {mdi:.1f}", "filter": f"ADX {adx:.1f} ({'PASS' if adx >= 20 else 'LOW'})"}
        latest = compute_fibonacci_pullback(df_raw).iloc[-1]
        p, f618, ema, td, sd = float(latest["close"]), float(latest["fib_618"]), float(latest["ema"]), int(latest["trend_dir"]), int(latest["signal_dir"])
        sig = "NONE"
        with self.lock:
            prev = self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"]
            if sd == 1 and prev != 1:
                sig = "LONG"
            elif sd == -1 and prev != -1:
                sig = "SHORT"
            self.strategy_states[strat]["scanner_rows"][coin]["prev_dir"] = sd
        return p, sig, {"price": f"{p:.4f}", "indicator": f"Fib0.618 {f618:.4f}", "filter": f"EMA50 {ema:.4f} ({'UP' if td == 1 else 'DN'})"}

    def _fetch_coin_df(self, coin: str):
        ordered = list(self.exchanges)
        if self.active_exchange_name:
            ordered.sort(key=lambda item: 0 if item[0] == self.active_exchange_name else 1)
        last_err = None
        for ex_name, ex in ordered:
            try:
                if ex_name not in self.loaded_exchanges:
                    ex.load_markets()
                    self.loaded_exchanges.add(ex_name)
                sym = resolve_symbol(ex, coin)
                ohlcv = ex.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=150)
                if ohlcv and len(ohlcv) >= 30:
                    if self.active_exchange_name != ex_name:
                        self.active_exchange_name = ex_name
                        for s in self.strategy_names:
                            self.append_log(f"Using market data source: {ex_name}", s)
                    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
                    df["dt"] = pd.to_datetime(df["timestamp"], unit="ms")
                    return df
            except Exception as e:
                last_err = f"{ex_name}: {str(e)[:90]}"
        raise RuntimeError(last_err or "All exchanges failed")

    def _bot_loop(self):
        while not self.stop_event.is_set():
            try:
                coins = sorted({c for cs in STRATEGY_COINS.values() for c in cs})
                dfs = {}
                for c in coins:
                    if self.stop_event.is_set():
                        break
                    try:
                        dfs[c] = self._fetch_coin_df(c)
                    except Exception as e:
                        self.append_log(f"[{c}] Fetch error: {str(e)[:120]}")

                changed = False
                for s, cs in STRATEGY_COINS.items():
                    upnl = 0.0
                    for c in cs:
                        if c not in dfs:
                            continue
                        p, sig, info = self._eval_coin(s, c, dfs[c])
                        with self.lock:
                            st = self.strategy_states[s]
                            if c in st["open_positions"]:
                                pos = st["open_positions"][c]
                                liq_p = float(pos["liq_price"])
                                pnl = self._pnl(pos, p)
                                pos["current_price"], pos["live_pnl"] = p, pnl
                                pos["peak_pnl"] = max(float(pos["peak_pnl"]), pnl)
                                if float(pos["peak_pnl"]) >= TRAIL_START:
                                    pos["trail_active"] = True
                                reason = None
                                if is_price_liquidated(pos["side"], p, liq_p, pnl):
                                    reason = f"LIQUIDATED (@ {liq_p:.4f})"
                                elif pnl >= TP_DOLLARS:
                                    reason = f"TP (+${TP_DOLLARS:.0f})"
                                elif pnl <= SL_DOLLARS:
                                    reason = f"SL (${SL_DOLLARS:.0f})"
                                elif pos["trail_active"] and pnl <= TRAIL_LOCK:
                                    reason = f"Trail Lock (+${TRAIL_LOCK:.0f})"
                                if reason:
                                    self._close_locked(st, c, pos, p, pnl, reason)
                                    del st["open_positions"][c]
                                    changed = True
                                else:
                                    upnl += pnl
                            elif sig in ("LONG", "SHORT") and len(st["open_positions"]) < MAX_OPEN_TRADES:
                                liq_p = estimate_liq_price(p, sig, LEVERAGE)
                                st["open_positions"][c] = {"strategy": safe_slug(s)[:8].upper(), "side": sig, "entry": p, "liq_price": liq_p, "current_price": p, "live_pnl": 0.0, "peak_pnl": 0.0, "trail_active": False}
                                changed = True
                            st["scanner_rows"][c].update({"price": info["price"], "indicator": info["indicator"], "filter": info["filter"], "signal": sig, "status": "IN TRADE" if c in st["open_positions"] else "SCANNING", "updated": datetime.now().strftime("%H:%M:%S")})
                        st["unrealized_pnl"] = upnl
                if changed:
                    with self.lock:
                        self._save_state_locked()
            except Exception as e:
                self.append_log(f"Loop error: {str(e)[:140]}")
            for _ in range(50):
                if self.stop_event.is_set():
                    break
                time.sleep(0.1)

    def payload(self) -> dict:
        with self.lock:
            s = self.selected_strategy
            st = self.strategy_states[s]
            return {
                "running": self.running, "dry_run": self.dry_run, "strategies": self.strategy_names,
                "selected_strategy": s, "max_open_trades": MAX_OPEN_TRADES, "open_count": len(st["open_positions"]),
                "liquidations": st["liquidated_count"], "unrealized_pnl": st["unrealized_pnl"], "realized_pnl": st["realized_pnl"],
                "scanner": [{"coin": c, **st["scanner_rows"][c]} for c in st["coins"]],
                "positions": [{"coin": c, "strategy": p["strategy"], "side": p["side"], "entry": f"{p['entry']:.4f}", "liq_price": f"{p['liq_price']:.4f}", "current": f"{p['current_price']:.4f}", "live_pnl": f"${p['live_pnl']:+.2f}", "live_pnl_num": p["live_pnl"], "peak_pnl": f"${p['peak_pnl']:+.2f}", "trail_lock": f"+${TRAIL_LOCK:.0f} ACTIVE" if p.get("trail_active") else "Waiting (+$25)"} for c, p in st["open_positions"].items()],
                "history": [{"time": t["time"], "coin": t["coin"], "side": t["side"], "entry": f"{t['entry']:.4f}", "liq_price": f"{t['liq_price']:.4f}", "exit": f"{t['exit']:.4f}", "pnl": f"${t['pnl']:+.2f}", "pnl_num": t["pnl"], "reason": t["reason"]} for t in reversed(st["closed_trades"])],
                "logs": list(st["log_lines"]), "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
bot_engine = FuturesBotEngine(os.path.join(BASE_DIR, "runtime_data"))
app = Flask(__name__)

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#0f172a" />
  <link rel="icon" type="image/svg+xml" href="/logo.svg" />
  <title>15m Futures Bot</title>
  <style>
    body { margin: 0; font-family: Arial, sans-serif; background: #0f172a; color: #e2e8f0; }
    .bar { background: #111827; padding: 12px 16px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; border-bottom: 1px solid #1e293b; }
    .brand { display: flex; align-items: center; gap: 10px; color: #38bdf8; font-weight: 700; }
    .brand img { width: 32px; height: 32px; border-radius: 8px; display: block; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; padding: 12px 16px; }
    .kpi { background: #1e293b; padding: 10px 12px; border-radius: 8px; border: 1px solid #334155; }
    .wrap { padding: 0 16px 20px; display: flex; flex-direction: column; gap: 14px; }
    .tbox { overflow-x: auto; background: #111827; border-radius: 8px; border: 1px solid #1e293b; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 8px; text-align: center; border-bottom: 1px solid #1e293b; white-space: nowrap; }
    th { background: #1e293b; }
    button, select { padding: 6px 10px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #fff; cursor: pointer; }
    .pos { color: #22c55e; font-weight: 700; }
    .neg { color: #ef4444; font-weight: 700; }
    .logs { background: #020617; padding: 10px; height: 220px; overflow-y: auto; border-radius: 8px; font-family: monospace; font-size: 12px; white-space: pre-wrap; border: 1px solid #1e293b; }
  </style>
</head>
<body>
  <div class="bar">
    <div class="brand"><img src="/logo.svg" alt="Logo" /><span id="title">15m Futures Bot</span></div>
    <div>
      <select id="strat" onchange="post('/api/strategy',{strategy:this.value})"></select>
      <label style="margin:0 8px;color:#f59e0b;"><input type="checkbox" id="dry" onchange="post('/api/dry-run',{dry_run:this.checked})" checked /> Dry-Run</label>
      <button id="btnStart" type="button" onclick="post('/api/start')">Start</button>
      <button id="btnStop" type="button" onclick="post('/api/stop')">Stop</button>
    </div>
  </div>
  <div class="kpis">
    <div class="kpi"><div>Status</div><div id="st">-</div></div>
    <div class="kpi"><div>Open</div><div id="op">0 / 5</div></div>
    <div class="kpi"><div>Liquidations</div><div id="lq">0</div></div>
    <div class="kpi"><div>Unrealized PnL</div><div id="up">$+0.00</div></div>
    <div class="kpi"><div>Realized PnL</div><div id="rp">$+0.00</div></div>
  </div>
  <div class="wrap">
    <div class="tbox"><table><thead><tr><th>Coin</th><th>Price</th><th>Indicator</th><th>Filter</th><th>Signal</th><th>Status</th><th>Updated</th></tr></thead><tbody id="sc"></tbody></table></div>
    <div class="tbox"><table><thead><tr><th>Coin</th><th>Side</th><th>Entry</th><th>Liq</th><th>Current</th><th>Live PnL</th><th>Peak</th><th>Trail</th><th>Action</th></tr></thead><tbody id="ps"></tbody></table></div>
    <div class="logs" id="lg">Connecting to server...</div>
  </div>
  <script>
    const fmt = n => (n >= 0 ? '+$' : '-$') + Math.abs(n).toFixed(2);
    async function post(u, b={}) {
      try {
        const r = await fetch(u, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(b)});
        if (!r.ok) throw new Error('HTTP ' + r.status);
        await tick();
      } catch (e) {
        document.getElementById('lg').textContent = 'Action error: ' + e;
      }
    }
    async function tick() {
      try {
        const res = await fetch('/api/state');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const d = await res.json();
        const s = document.getElementById('strat');
        if (s.options.length !== d.strategies.length) {
          s.innerHTML = '';
          d.strategies.forEach(x => { const o = document.createElement('option'); o.value = x; o.textContent = x; s.appendChild(o); });
        }
        s.value = d.selected_strategy;
        document.getElementById('dry').checked = d.dry_run;
        document.getElementById('st').textContent = d.running ? 'RUNNING' : 'STOPPED';
        document.getElementById('op').textContent = `${d.open_count} / ${d.max_open_trades}`;
        document.getElementById('lq').textContent = d.liquidations;
        document.getElementById('up').textContent = fmt(d.unrealized_pnl);
        document.getElementById('rp').textContent = fmt(d.realized_pnl);
        document.getElementById('sc').innerHTML = d.scanner.map(r => `<tr><td>${r.coin}</td><td>${r.price}</td><td>${r.indicator}</td><td>${r.filter}</td><td>${r.signal}</td><td>${r.status}</td><td>${r.updated}</td></tr>`).join('');
        document.getElementById('ps').innerHTML = d.positions.length ? d.positions.map(p => `<tr><td>${p.coin}</td><td>${p.side}</td><td>${p.entry}</td><td>${p.liq_price}</td><td>${p.current}</td><td class="${p.live_pnl_num>=0?'pos':'neg'}">${p.live_pnl}</td><td>${p.peak_pnl}</td><td>${p.trail_lock}</td><td><button type="button" onclick="post('/api/close-trade',{coin:'${p.coin}'})">Close</button></td></tr>`).join('') : `<tr><td colspan="9">No open positions</td></tr>`;
        document.getElementById('lg').textContent = d.logs.length ? d.logs.join('\n') : 'No logs yet.';
      } catch (e) {
        document.getElementById('st').textContent = 'ERROR';
        document.getElementById('lg').textContent = 'Dashboard fetch error: ' + e;
      }
    }
    tick(); setInterval(tick, 1500);
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/health")
def health():
    return jsonify({"ok": True})


@app.route("/logo.svg")
def logo_svg():
    return Response(SVG_LOGO, mimetype="image/svg+xml")


@app.route("/api/state")
def api_state():
    return jsonify(bot_engine.payload())


@app.route("/api/start", methods=["POST"])
def api_start():
    return jsonify(bot_engine.start())


@app.route("/api/stop", methods=["POST"])
def api_stop():
    return jsonify(bot_engine.stop())


@app.route("/api/strategy", methods=["POST"])
def api_strategy():
    return jsonify(bot_engine.set_strategy((request.get_json(silent=True) or {}).get("strategy", "")))


@app.route("/api/dry-run", methods=["POST"])
def api_dry_run():
    return jsonify(bot_engine.set_dry_run((request.get_json(silent=True) or {}).get("dry_run", True)))


@app.route("/api/close-trade", methods=["POST"])
def api_close_trade():
    b = request.get_json(silent=True) or {}
    return jsonify(bot_engine.close_trade(b.get("coin", ""), b.get("strategy")))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), threaded=True)
