# trade-15m Deployment Bundle

## Contents
- `app.py`: Flask application exposing `app` for Gunicorn (`gunicorn app:app`), including the 3 updated exit rules, 7 strategies across 19 coin pairs, ~3s poll interval, and automatic `BalanceTracker` updates into `available_balance`.
- `Procfile`: Railway web process command (`web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4`).
- `requirements.txt`: Python dependencies.

## Updated Rules Summary
1. Exit Logic:
   - Peak < $6: Dynamic trailing SL (`peak_pnl - $10`, floor `-$10`).
   - Peak in [$6, $9): Profit protection closes at `<= +$1.00`.
   - Early Profit Lock in [$9, $15):
     - >= $9 (crossed) -> <= $6
     - >= $10 -> <= $7
     - >= $11 -> <= $8
     - >= $12 -> <= $10
     - >= $13 -> <= $11
     - >= $14.75 -> <= $12
     Records actual `current_pnl` at close.
   - Upper Trailing:
     - $15 <= Peak <= $50: `current_pnl <= peak_pnl - $4`
     - Peak > $50: `current_pnl <= peak_pnl - $5`
2. Strategy Coins: 7 strategies, 19 strategy-coin pairs (`ADX + DI Crossover` removed; `SUI` removed from `Supertrend + ADX` and `VWAP + Volume`; `BTC`/`ETH` removed from `S/R Rejection + 15m L/S Plan` and `S/R Rejection + EMA 20/50`; `AVAX` removed from `S/R Rejection + 15m Auto`).
3. Poll Interval: `3.0` seconds.
4. Balance Tracker: Adds realized `net_profit` directly to `available_balance`.
