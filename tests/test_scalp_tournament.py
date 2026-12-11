"""Tests for the 30-min NSE index scalp tournament preset and scorecard."""
from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.scalp_tournament import load_scalp_preset, run_scalp_tournament
from tvlab.strategy.scalp import ScalpLifecycleConfig

IST = ZoneInfo("Asia/Kolkata")


def test_scalp_preset_matches_lifecycle_and_exit_contract():
    raw = load_scalp_preset(Path("config/presets/indian_index_scalp_30m.yaml"))
    lc = ScalpLifecycleConfig.from_yaml(Path("config/presets/indian_index_scalp_30m.yaml"))
    assert lc.max_position_age_min == 30.0
    assert lc.max_total_idea_age_min == 35.0
    assert lc.hard_time_stop is True
    assert lc.mode == "dynamic"
    assert raw["exit_policy"]["keep_hard_target_in_dynamic"] is True
    assert raw["exit_policy"]["failed_breakout_stop"] is False


def test_scalp_tournament_scores_grid_and_marks_short_history_smoke_only():
    rng = np.random.default_rng(77)
    days = pd.bdate_range("2026-11-01", periods=20, tz=IST)
    parts = [pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST) for d in days]
    idx = parts[0].append(parts[1:])

    def _mk_df(base: float) -> pd.DataFrame:
        c = base * np.exp(np.cumsum(rng.normal(0.0, 0.0018, size=len(idx))))
        return pd.DataFrame(
            {
                "open": np.roll(c, 1),
                "high": c * 1.002,
                "low": c * 0.998,
                "close": c,
                "volume": np.zeros(len(idx)),
            },
            index=idx,
        )

    bars = {"NIFTY": _mk_df(25500.0), "BANKNIFTY": _mk_df(63000.0)}
    scorecard, summary = run_scalp_tournament(
        bars_by_symbol=bars,
        preset_path=Path("config/presets/indian_index_scalp_30m.yaml"),
        quick=True,
    )
    assert not scorecard.empty
    assert summary["data_sufficiency"] == "smoke_only"
    assert summary["promotable"] is False
    assert summary["global_n_trials"] >= len(scorecard)
    required_cols = {
        "strategy",
        "net_expectancy_inr",
        "profit_factor",
        "dsr",
        "time_exit_pct",
        "max_loss_streak",
    }
    assert required_cols.issubset(scorecard.columns)


def test_calendar_oos_folds_counts_15d_blocks_over_long_history():
    from scripts.scalp_tournament import _calendar_oos_folds

    # 90 calendar days of trades (1 trade/day) -> train 45d + test 15d yields 3 folds of 15 trades (>=10)
    dates = pd.date_range("2026-09-01 10:00", periods=90, freq="1D", tz=IST)
    tdf = pd.DataFrame({"entry_time": dates})
    assert _calendar_oos_folds(tdf, train_days=45, test_days=15) == 3
