# Daily NSE Trading & Global Scanner Guide (`tvlab`)

Consolidated daily schedule, commands, selection rules, and risk guardrails across every live NSE scanner in `tvlab`.

---

## 1. Daily Trading Timetable (`IST`)

| Time (`IST`) | Command to Run | Strategy / Section | Rule & Why That Window |
| :--- | :--- | :--- | :--- |
| **Sunday / Monday `08:30–09:00`** | `.\.venv\Scripts\tvlab.exe delivery weekly` *(or `global --refresh-weekly`)* | **Weekly NIFTY 500 Fundamentals** | Refreshes `MCap >= ₹3,000 Cr`, `ROE >= 10%`, non-shrinking EPS/sales, sector-aware `D/E <= 2.0` & `CR >= 1.0` (skipped for Financials), and `7d` earnings blackout. Valid for 7 days (`data/watchlists/nifty500_delivery_weekly.json`). |
| **`08:45–09:05`** *(or previous evening)* | `.\.venv\Scripts\tvlab.exe delivery scan` | **`1W–1M` Delivery Swing Orders** | Prepares `09:15` opening limit orders capped at `NextOpen <=` (`+1.5%` gap guard). **Cancel/skip** any pick pre-opening above `entry_max_open`. |
| **`09:15–09:30`** | *Wait / Square off prior Futures BTST* | Opening Range Formation | **No new intraday ORB/option entries** — the 15m opening range (`3 × 5m` bars) is still forming and option spreads are widest. *(If holding an overnight Futures BTST position, exit `09:15–09:20`.)* |
| **`09:45–11:15`** *(Prime Window)* | `.\.venv\Scripts\tvlab.exe global` *(or `options scan --top-fo 40 --engine both --weak`)* | **Intraday Option Buying + Index Flow + Monthly F&O Overlay** | **Best intraday window:** ORB is complete (`>= 09:31`), morning stock-option spreads and volume stabilize after `09:45`, `ΔOI` flow becomes meaningful, and breakouts remain inside `-0.25R..+0.35R` (`max_entry_tod = 11:30`). Also prime (`09:45–10:30`) for **Monthly F&O Option Overlays** on Delivery picks. |
| **`11:30–14:00`** *(Selective Only)* | `.\.venv\Scripts\tvlab.exe options scan --top-fo 40 --engine both --weak` | **Pullbacks & Short-Covering Re-entries** | ORB stops generating *new* breakout triggers after `11:30`; only consider clean pullbacks back into `-0.25R..+0.35R` confirmed by `CALL_SHORT_COVERING` / `PUT_SUPPORT_BUILD` (or `NIFTY` Donchian swings). |
| **After `14:15`** *(Intraday Options)* | *Stand aside for new intraday options* | **Intraday Risk Cutoff** | Less than `70` minutes remain before the `15:25 IST` mandatory square-off — unfavorable time-to-target vs theta/spread. |
| **`15:10–15:22`** *(Optional)* | `.\.venv\Scripts\tvlab.exe global --with-btst --live-bar` | **1. Same-day Delivery Preview (`--live-bar`)**<br>**2. Futures BTST (`+1%..+8%`)** | Daily bars are ~95% formed. Preview `--live-bar` Delivery breakouts near the close, **or** check `+1%..+8%` BTST setups (`15:15–15:25` entry in **Stock Futures only** at `~8.2 bp` RT; **avoid** 1-night Cash Delivery at `~31 bp` RT). |
| **`15:25`** | *Close all open intraday options* | **Intraday Square-Off** | Matches `exit_tod = "15:25"` in backtests. |
| **`15:45–20:00`** *(Relaxed Routine)* | `.\.venv\Scripts\tvlab.exe delivery scan` *(or `global`)* | **`1W–1M` Delivery Swing Planning (Best)** | Today’s `1d` bar is **100% settled** (avoids forming-bar/stale-bar traps). Select `* PICK` stocks (`max 8 slots`, `max 2/sector`) and queue next-day `09:15` limit orders (`<= entry_max_open`). |

---

## 2. Quick Command Reference

- **All-in-One Global Scan (Index COA/PCR + Intraday Options Strong & Weak + Top-500 Delivery + F&O Overlay):**
  ```powershell
  .\.venv\Scripts\tvlab.exe global
  ```
  Useful flags: `--with-btst`, `--capital 500000`, `--max-slots 8`, `--max-per-sector 2`, `--refresh-weekly`, `--live-bar`, `--out output\global.json`, `--json`.

- **Intraday Option Buying Only:**
  - Strict (`strong`, weekly-calibrated default):
    ```powershell
    .\.venv\Scripts\tvlab.exe options scan --top-fo 40 --engine both
    ```
  - Monthly stock-option calibrated (`--weak` + liquid `0.45–0.70` delta strike picker):
    ```powershell
    .\.venv\Scripts\tvlab.exe options scan --top-fo 40 --engine both --weak
    ```

- **`1W–1M` Top-500 Delivery Swing Only:**
  - Weekly fundamental refresh (run once a week):
    ```powershell
    .\.venv\Scripts\tvlab.exe delivery weekly
    ```
  - Daily technical COMBO scan:
    ```powershell
    .\.venv\Scripts\tvlab.exe delivery scan --capital 500000
    ```

---

## 3. What Each Scanner Checks & Why

### A. Index Positioning (`NIFTY` & `BANKNIFTY`)
- Reads Support/Resistance walls, `WTT`/`WTB` ratios, `COA` regime, `EOS`/`EOR` levels, `OI PCR`, `Vol PCR`, and intraday net writer flow (`ΔPE OI - ΔCE OI`).
- Observational/context guide; helps avoid buying breakouts right into heavy fresh Call/Put writing caps.

### B. Intraday Option Buying (`src/tvlab/screener/options_scan.py`)
- **Measured Signal/Stop Core (identical in both `Strong` and `--weak`):**
  - ORB (`09:15–09:30` range, `max_chase_ratio = 0.75`, `stop_mode = midpoint_on_wide`), `min_entry_r = -0.25 .. max_entry_r = +0.35`, `max_scan_tod = 14:15`, `HTF_1d` + `NIFTY HTF` alignment, causal `RV20 >= 11%` (index capped `<= 22%`), `IV/RV <= 1.05`, and cleared `STRONG` wall check (`0 <= strong_dist < 1.5%`).
- **Liquidity Modes & Flow Guards:**
  - **Strong (default):** `volume >= 3,000`, `OI >= 2,000`, `spread <= 0.60%`, exact `0.60` delta strike.
  - **`--weak`:** Monthly stock options `volume >= 750`, `OI >= 750`, `spread <= 1.25%` (Index `volume >= 1,000`, `OI >= 2,000`, `spread <= 0.80%`), picking the most liquid strike within `0.45–0.70` delta, **plus** hard vetoes against opposing wall writing (`CALL_WRITING_CAP` / `PUT_WRITING_FLOOR`), intraday `NIFTY` counter-tape breakdowns, and opposing `NIFTY` net writer bias.
- **Flow Tags (logged to `data/scan_log.jsonl`):**
  - `CALL_SHORT_COVERING` / `PUT_SHORT_COVERING` (best momentum confirmation: wall `changeinOpenInterest < 0`), `PUT_SUPPORT_BUILD`, `CALL_WRITING_CAP` / `PUT_WRITING_FLOOR`.

### C. `1W–1M` Top-500 Delivery Swing COMBO (`src/tvlab/screener/delivery_swing.py`, `config/presets/indian_delivery_swing.yaml`)
- **Weekly Fundamental Filter (`NIFTY 500`):** Keeps ~`300` liquid quality companies (`MCap >= ₹3,000 Cr`, `ROE >= 10%`, non-shrinking EPS/sales, `D/E <= 2.0` & `CR >= 1.0` for non-financials, `7d` earnings blackout; skips `free_cash_flow` since TradingView only populates it on ~2.4% of NSE names and skips D/E/CR for Financials).
- **Daily COMBO Engine (`>= ₹15 Cr/day` 20d median turnover, stale-bar guarded):**
  - `DONCHIAN_20` (`20d` high breakout, `2x ATR(14)` stop, `2.5R` target, `25d` max hold) — active **only** when `RS Top 20%` (`125d-to-5d` return) **and** market breadth `>= 45%` above `EMA(50)`.
  - `SMC_SWEEP` (`1d` liquidity sweep + BOS/CHoCH, `1.8x ATR` stop, `2.5R` target, `30d` max hold) — active in all breadth regimes.
  - Portfolio caps: `max 8` open slots, `max 2` picks per sector.
- **Reproduced Backtest (`241` liquid `NIFTY 500` survivors, `40 bp` RT delivery cost, gap-aware stops, long only; `config/presets/indian_delivery_swing.REPORT.md`):**
  - Design (`2021–2024`): `+14.4%` (`+3.4% CAGR`, Sharpe `0.28`, MTM DD `-31.4%`, `n=463`) — **fails the preset's own kill criterion (`>= +20% CAGR` and `<= 27% DD`), so do not trade this preset.**
  - Hold-Out (`2025–2026`, `^NSEI = +7.9%`): `+31.6%` (`+15.5% CAGR`, Sharpe `1.06`, MTM DD `-9.0%`, `n=221`) — the claim's `+20.7%` is this reconstruction's *gross* (`0 bp`) hold-out, so the original most likely did not charge the full `40 bp`; that is a hypothesis, not a validation. The original claim was `+26.2%` design / `+20.7%` hold-out on `238` names and is not reproducible in the repository.

### D. BTST `+1%..+8%` (`docs/BTST.md`)
- Cost-test finding: `~31 bp` cash delivery round-trip turns `+15.5 bp` average overnight capture into `-15.5 bp` net. Only inspect via `--with-btst` near `15:10–15:22 IST` if executing in **F&O Stock Futures** (`~8.2 bp` RT); skip 1-night Cash Delivery BTST.
