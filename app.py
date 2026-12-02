import os
import time
import threading
import logging
from typing import Dict, List, Optional, Tuple
from flask import Flask, jsonify, request, render_template_string

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("Trade15mBot")

app = Flask(__name__)

# ==============================================================================
# 1. DATA FETCH & MONITORING INTERVAL (~3 SECONDS)
# ==============================================================================
POLL_INTERVAL_SECONDS: float = 3.0
SIGNAL_TIMEFRAME: str = "15m"

# ==============================================================================
# 2. UPDATED STRATEGY_COINS MAPPING (7 STRATEGIES, 19 STRATEGY-COIN PAIRS)
# ==============================================================================
STRATEGY_COINS: Dict[str, List[str]] = {
    "Supertrend + ADX": [
        "AVAX/USDT",
        "SOL/USDT",
        "ETH/USDT",
        "BTC/USDT",
    ],
    "VWAP + Volume": [
        "AVAX/USDT",
        "ETH/USDT",
        "LINK/USDT",
    ],
    "11 Fibonacci Pullback": [
        "ETH/USDT",
    ],
    "EMA 9/15 Crossover (Multi-Coin)": [
        "BTC/USDT",
        "ETH/USDT",
        "AVAX/USDT",
        "SOL/USDT",
        "SUI/USDT",
    ],
    "S/R Rejection + 15m L/S Plan": [
        "AVAX/USDT",
        "SOL/USDT",
    ],
    "S/R Rejection + 15m Auto": [
        "BTC/USDT",
        "ETH/USDT",
    ],
    "S/R Rejection + EMA 20/50": [
        "SOL/USDT",
        "LINK/USDT",
    ],
}

# ==============================================================================
# 3. UPDATED EXIT & PROFIT LOCK LOGIC
# ==============================================================================
DYNAMIC_SL_MAX_PEAK: float = 6.0          # Peak < $6 -> dynamic trail: peak_pnl - $10
PROFIT_PROTECTION_MIN_PEAK: float = 6.0   # Peak >= $6 and < $9 -> close if pullback <= +$1.00
PROFIT_PROTECTION_MAX_PEAK: float = 9.0
PROFIT_PROTECTION_FLOOR: float = 1.0

EARLY_LOCK_TIERS: List[Tuple[float, float, float]] = [
    (9.00, 10.00, 6.00),    # Cross > $9 -> drops to <= $6 -> close
    (10.00, 11.00, 7.00),   # Reaches >= $10 -> drops to <= $7 -> close
    (11.00, 12.00, 8.00),   # Reaches >= $11 -> drops to <= $8 -> close
    (12.00, 13.00, 10.00),  # Reaches >= $12 -> drops to <= $10 -> close
    (13.00, 14.75, 11.00),  # Reaches >= $13 -> drops to <= $11 -> close
    (14.75, 15.00, 12.00),  # Touches >= $14.75 -> drops to <= $12 -> close
]

UPPER_TRAIL_START_PEAK: float = 15.0
UPPER_TRAIL_TIER2_PEAK: float = 50.0
UPPER_TRAIL_DIFF_LOW: float = 4.0         # $15 <= peak <= $50 -> close if current_pnl <= peak_pnl - $4
UPPER_TRAIL_DIFF_HIGH: float = 5.0        # peak > $50 -> close if current_pnl <= peak_pnl - $5


class BalanceTracker:
    def __init__(self, initial_available_balance: float = 200.0) -> None:
        self.base_balance: float = float(initial_available_balance)
        self.available_balance: float = float(initial_available_balance)
        self.cumulative_net_profit: float = 0.0

    def apply_closed_trade_net_profit(self, net_profit: float) -> float:
        realized = float(net_profit)
        self.cumulative_net_profit += realized
        self.available_balance += realized
        return self.available_balance

    def get_snapshot(self) -> Dict[str, float]:
        return {
            "base_balance": round(self.base_balance, 2),
            "cumulative_net_profit": round(self.cumulative_net_profit, 2),
            "available_balance": round(self.available_balance, 2),
        }


balance_tracker = BalanceTracker(initial_available_balance=float(os.getenv("INITIAL_BALANCE", "200.0")))


def compute_dynamic_sl(peak_pnl: float, base_sl: float = -10.0) -> float:
    return max(base_sl, peak_pnl - 10.0)


def evaluate_exit_condition(
    current_pnl: float,
    peak_pnl: float,
    crossed_nine: bool = False,
) -> Tuple[bool, Optional[str], Optional[float]]:
    effective_peak = max(peak_pnl, current_pnl)

    if effective_peak >= UPPER_TRAIL_START_PEAK:
        trail_diff = UPPER_TRAIL_DIFF_HIGH if effective_peak > UPPER_TRAIL_TIER2_PEAK else UPPER_TRAIL_DIFF_LOW
        trail_trigger = effective_peak - trail_diff
        if current_pnl <= trail_trigger:
            tier_label = ">$50 ($5 trail)" if effective_peak > UPPER_TRAIL_TIER2_PEAK else "$15-$50 ($4 trail)"
            return True, f"UPPER_TRAIL_{tier_label}: peak={effective_peak:.2f}, trigger={trail_trigger:.2f}", current_pnl
        return False, None, None

    if effective_peak >= 9.00:
        for min_p, max_p, trigger_pnl in EARLY_LOCK_TIERS:
            if min_p <= effective_peak < max_p:
                if min_p == 9.00 and not crossed_nine and effective_peak == 9.00:
                    return False, None, None
                if current_pnl <= trigger_pnl:
                    return (
                        True,
                        f"EARLY_LOCK [{min_p:.2f}-{max_p:.2f}): peak={effective_peak:.2f}, trigger={trigger_pnl:.2f}",
                        current_pnl,
                    )
                return False, None, None

    if PROFIT_PROTECTION_MIN_PEAK <= effective_peak < PROFIT_PROTECTION_MAX_PEAK:
        if current_pnl <= PROFIT_PROTECTION_FLOOR:
            return (
                True,
                f"PROFIT_PROTECTION [6-9): peak={effective_peak:.2f}, floor={PROFIT_PROTECTION_FLOOR:.2f}",
                current_pnl,
            )
        return False, None, None

    dyn_sl = compute_dynamic_sl(effective_peak)
    if current_pnl <= dyn_sl:
        return True, f"DYNAMIC_SL (<$6): peak={effective_peak:.2f}, sl={dyn_sl:.2f}", current_pnl

    return False, None, None


bot_state = {
    "running": True,
    "poll_interval_seconds": POLL_INTERVAL_SECONDS,
    "timeframe": SIGNAL_TIMEFRAME,
    "last_poll_timestamp": None,
    "open_trades": [],
    "closed_trades": [],
}
state_lock = threading.Lock()


def monitor_loop() -> None:
    while True:
        with state_lock:
            is_running = bot_state["running"]
            interval = bot_state["poll_interval_seconds"]
            open_trades = list(bot_state["open_trades"])

        if is_running:
            updated_open = []
            newly_closed = []

            for trade in open_trades:
                current_pnl = float(trade.get("current_pnl", 0.0))
                peak_pnl = max(float(trade.get("peak_pnl", current_pnl)), current_pnl)
                crossed_nine = bool(trade.get("crossed_nine", False)) or (peak_pnl > 9.0)
                trade["peak_pnl"] = peak_pnl
                trade["crossed_nine"] = crossed_nine

                should_close, reason, recorded_pnl = evaluate_exit_condition(
                    current_pnl=current_pnl,
                    peak_pnl=peak_pnl,
                    crossed_nine=crossed_nine,
                )
                if should_close and recorded_pnl is not None:
                    trade["close_reason"] = reason
                    trade["realized_pnl"] = round(recorded_pnl, 2)
                    newly_closed.append(trade)
                else:
                    updated_open.append(trade)

            with state_lock:
                bot_state["last_poll_timestamp"] = time.time()
                bot_state["open_trades"] = updated_open
                for closed in newly_closed:
                    balance_tracker.apply_closed_trade_net_profit(closed["realized_pnl"])
                    bot_state["closed_trades"].append(closed)

        time.sleep(interval)


worker_thread = threading.Thread(target=monitor_loop, daemon=True)
worker_thread.start()


@app.route("/")
def index():
    html = """
    <!doctype html>
    <html>
    <head><title>trade-15m Bot Status</title></head>
    <body>
        <h2>trade-15m Trading Bot Running</h2>
        <p>Poll Interval: {{ interval }}s | Timeframe: {{ tf }}</p>
        <p>Balance: {{ balance }}</p>
        <p>Active Strategies: {{ strat_count }} | Pairs: {{ pair_count }}</p>
    </body>
    </html>
    """
    return render_template_string(
        html,
        interval=POLL_INTERVAL_SECONDS,
        tf=SIGNAL_TIMEFRAME,
        balance=balance_tracker.get_snapshot(),
        strat_count=len(STRATEGY_COINS),
        pair_count=sum(len(v) for v in STRATEGY_COINS.values()),
    )


@app.route("/health")
def health():
    with state_lock:
        return jsonify({
            "status": "ok",
            "running": bot_state["running"],
            "poll_interval_seconds": bot_state["poll_interval_seconds"],
            "timeframe": bot_state["timeframe"],
            "strategies_count": len(STRATEGY_COINS),
            "strategy_coin_pairs_count": sum(len(v) for v in STRATEGY_COINS.values()),
            "balance": balance_tracker.get_snapshot(),
        })


@app.route("/config")
def get_config():
    return jsonify({
        "poll_interval_seconds": POLL_INTERVAL_SECONDS,
        "timeframe": SIGNAL_TIMEFRAME,
        "strategy_coins": STRATEGY_COINS,
        "exit_rules": {
            "dynamic_sl_max_peak": DYNAMIC_SL_MAX_PEAK,
            "profit_protection_range": [PROFIT_PROTECTION_MIN_PEAK, PROFIT_PROTECTION_MAX_PEAK],
            "profit_protection_floor": PROFIT_PROTECTION_FLOOR,
            "early_lock_tiers": EARLY_LOCK_TIERS,
            "upper_trail_start_peak": UPPER_TRAIL_START_PEAK,
            "upper_trail_tier2_peak": UPPER_TRAIL_TIER2_PEAK,
            "upper_trail_diff_low": UPPER_TRAIL_DIFF_LOW,
            "upper_trail_diff_high": UPPER_TRAIL_DIFF_HIGH,
        },
    })


@app.route("/simulate-close", methods=["POST"])
def simulate_close():
    payload = request.get_json(force=True, silent=True) or {}
    net_profit = float(payload.get("net_profit", 0.0))
    with state_lock:
        updated = balance_tracker.apply_closed_trade_net_profit(net_profit)
        snap = balance_tracker.get_snapshot()
    return jsonify({"applied_net_profit": net_profit, "new_available_balance": updated, "snapshot": snap})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
