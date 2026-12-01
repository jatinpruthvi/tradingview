"""The Variants, Options and Chain panels and their endpoints have no shared types.

Same failure mode as ``test_dashboard_daily.py``: a renamed key surfaces as
``undefined`` in a browser, silently, and only on the branch that has rows. Three
things get their own tests because each is the reason the panel exists:

* **The trial count reaches the DSR.** The variants runner's whole point is that
  searching thirteen hypotheses is not one test. If the payload dropped ``n_trials``
  or the note stopped naming it, the table would show thirteen unpenalised Sharpes
  and read as thirteen findings.
* **The option sweep states its model.** Those rows are Black-Scholes marks off
  trailing realised volatility, not observed fills. A table of returns with the
  assumptions only in the source is the failure this panel is built to avoid.
* **Reading the LTP chain never writes.** The panel is forward-collected and NSE
  cannot rebuild it, so ``GET /api/chain/ltp`` must not touch it. That is asserted by
  making the write raise.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tvlab.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX = REPO_ROOT / "dashboard" / "static" / "index.html"


@pytest.fixture(scope="module")
def script_body():
    html = INDEX.read_text(encoding="utf-8")
    m = re.search(r"<script>(.*)</script>", html, re.S)
    assert m, "no inline script in index.html"
    return m.group(1)


def _fn_body(script_body, name):
    """Slice one top-level function out of the inline script, to the next one.

    The boundary is whatever function comes next rather than a hardcoded neighbour -
    the same lesson ``test_dashboard_daily.py`` records: pinning the following
    function made the slice absorb it, and the contract test then demanded fields
    from an unrelated endpoint.
    """
    start = script_body.index(f"function {name}")
    rest = script_body[start + len(f"function {name}"):]
    m = re.search(r"\n(?:async\s+)?function\s+\w+\s*\(", rest)
    end = start + len(f"function {name}") + (m.start() if m else len(rest))
    assert start < end
    return script_body[start:end]


def _cfg():
    return load_config(market="us_equities", style="swing")


def _variant_frame(wf=False):
    base = dict(return_pct=1.0, sharpe=0.40, dsr=0.05, profit_factor=1.10,
                max_dd_pct=2.5, trades=40, win_rate=0.50, avg_r=0.08, fees=120.0,
                trials=13)
    extra = {"oos_return_pct": 0.9, "wf_windows": "2/5"} if wf else {}
    return pd.DataFrame([
        {**base, **extra, "variant": "baseline", "delta_ret_pct": np.nan,
         "delta_sharpe": np.nan, "delta_pf": np.nan,
         "description": "Plain ORB"},
        {**base, **extra, "variant": "confirm_close", "return_pct": 2.4, "sharpe": 0.65,
         "delta_ret_pct": 1.4, "delta_sharpe": 0.25, "delta_pf": 0.20,
         "description": "Close beyond the range"},
    ])


def _stub_variants(monkeypatch):
    """Replace the study with a frame shaped like the real one for this flag."""
    import tvlab.variants as V

    monkeypatch.setattr(
        V, "run_variants",
        lambda cfg, specs, **k: _variant_frame(wf=bool(k.get("use_walk_forward"))))


# ------------------------------------------------------------------- variants
def test_variants_payload_credits_every_trial(monkeypatch):
    """Searching N variants must not be presented as one test."""
    import tvlab.variants as V

    from tvlab.dashboard.app import _variants_payload

    monkeypatch.setattr(V, "run_variants", lambda *a, **k: _variant_frame())
    p = _variants_payload(_cfg(), universe="config")

    # The count must be whatever the suite actually runs - hard-coding it here is
    # what let the panel understate the search after variants were added.
    n_suite = len(V.orb_improvement_variants(session_tz="Asia/Kolkata"))
    assert p["n_trials"] == n_suite
    assert p["n_rows"] == 2
    assert p["rows"][0]["variant"] == "baseline"
    # NaN is not JSON: a baseline has no delta, and that must arrive as null.
    assert p["rows"][0]["delta_ret_pct"] is None
    assert p["rows"][1]["delta_ret_pct"] == 1.4
    assert str(n_suite) in p["note"] and "deflated Sharpe" in p["note"]


def test_the_variants_panel_reads_the_columns_the_api_sends(monkeypatch, script_body):
    from tvlab.dashboard.app import _variants_payload

    _stub_variants(monkeypatch)
    # The OOS columns only exist when walk-forward was asked for, so the contract is
    # checked in the mode that has them; the panel guards them behind `wf`.
    p = _variants_payload(_cfg(), universe="config", walk_forward=True)
    body = _fn_body(script_body, "renderVariants")

    used = set(re.findall(r"x\.([a-z_]+)", body))
    assert used <= set(p["rows"][0]) | {"error"}, used - set(p["rows"][0])
    assert p["walk_forward"] is True


def test_a_bad_variant_preset_is_a_400_not_a_traceback():
    from fastapi import HTTPException

    from tvlab.dashboard.app import _variants_payload

    with pytest.raises(ValueError):
        _variants_payload(_cfg(), preset="nope", universe="config")
    # And the endpoint turns it into a 400 rather than letting it escape.
    from tvlab.dashboard.app import create_app

    app = create_app(_cfg())
    route = next(r for r in app.routes if getattr(r, "path", "") == "/api/variants")
    with pytest.raises(HTTPException) as exc:
        route.endpoint(symbols=None, timeframe=None, preset="nope",
                       walk_forward=False, universe="config", max_symbols=None)
    assert exc.value.status_code == 400


# -------------------------------------------------------------------- options
def _option_frame():
    return pd.DataFrame([{
        "config": "atm_7dte_60m", "delta": 0.50, "dte": 7.0, "hold_bars": 12,
        "iv_markup": 1.05, "return_pct": -3.0, "sharpe": -0.40, "dsr": 0.0,
        "profit_factor": 0.80, "max_dd_pct": 6.0, "trades": 120, "win_rate": 0.31,
        "avg_r": -0.10, "fees": 500.0,
    }])


def test_the_option_sweep_states_its_model(monkeypatch):
    """The assumptions are part of the answer, not a footnote in the source."""
    import tvlab.backtest.options_sim as OS

    from tvlab.dashboard.app import _options_payload

    monkeypatch.setattr(OS, "run_option_study", lambda *a, **k: _option_frame())
    p = _options_payload(_cfg(), universe="config", strategy_name="orb")

    a = p["assumptions"]
    assert "Black-Scholes" in a["pricing"]
    assert a["fee_bps_per_side"] == 15.0
    assert a["spread_bps_per_side"] == 35.0
    assert a["premium_stop_pct"] == pytest.approx(40.0)
    assert p["rows"][0]["config"] == "atm_7dte_60m"
    assert "not observed fills" in p["note"]


def test_an_empty_option_sweep_is_a_data_outcome_not_a_crash(monkeypatch):
    import tvlab.backtest.options_sim as OS

    from tvlab.dashboard.app import _options_payload

    monkeypatch.setattr(OS, "run_option_study", lambda *a, **k: pd.DataFrame())
    p = _options_payload(_cfg(), universe="config", strategy_name="orb")
    assert p["rows"] == [] and p["n_rows"] == 0
    assert p["assumptions"], "assumptions must survive an empty table"


def test_the_options_panel_reads_the_columns_the_api_sends(monkeypatch, script_body):
    import tvlab.backtest.options_sim as OS

    from tvlab.dashboard.app import _options_payload

    monkeypatch.setattr(OS, "run_option_study", lambda *a, **k: _option_frame())
    p = _options_payload(_cfg(), universe="config", strategy_name="orb")
    body = _fn_body(script_body, "renderOptions")

    used = set(re.findall(r"x\.([a-z_]+)", body))
    assert used <= set(p["rows"][0]), used - set(p["rows"][0])


# ---------------------------------------------------------------- chain / LTP
def _ltp_row(symbol="NIFTY"):
    return {"as_of": "2026-11-26", "symbol": symbol, "ok": True, "fetched_at":
            "2026-11-26T10:00:00+05:30", "expiry": "2026-12-03", "dte": 7,
            "spot": 24000.0, "res_strike": 24100.0, "sup_strike": 23900.0,
            "ce_vol_wall": 24100.0, "pe_vol_wall": 23900.0,
            "res_wtt_ratio": 0.8, "res_wtb_ratio": 1.2, "sup_wtt_ratio": 1.1,
            "sup_wtb_ratio": 0.9, "eor": -0.8, "eos": 1.2,
            "eor_dist_pct": -0.42, "eos_dist_pct": 0.42,
            "res_state": "falling", "sup_state": "rising",
            "coa_regime": "coa", "error": None}


@pytest.fixture
def chain_stubs(monkeypatch):
    """A chain client that is never asked to open a socket."""
    import tvlab.data.option_chain as OC

    from tvlab.dashboard import app as A

    monkeypatch.setattr(A, "_chain_client", lambda: object())
    monkeypatch.setattr(OC, "snapshot_ltp",
                        lambda http, sym, **kw: _ltp_row(sym))
    return OC


def test_reading_the_ltp_chain_never_writes(chain_stubs, monkeypatch):
    """GET must not touch the one panel NSE cannot rebuild."""
    from tvlab.dashboard import app as A

    def boom(*a, **k):
        raise AssertionError("a read-only snapshot appended to the panel")

    monkeypatch.setattr(chain_stubs, "append_ltp_rows", boom)
    p = A._ltp_payload(symbols="nifty, banknifty", min_dte=0)

    assert p["recorded"] is False
    assert p["panel_rows"] is None and p["panel_days"] is None
    assert p["n_ok"] == p["n_rows"] == 2
    assert [r["symbol"] for r in p["rows"]] == ["NIFTY", "BANKNIFTY"]
    assert "Record-only" in p["note"]


def test_recording_reports_what_the_panel_now_holds(chain_stubs, monkeypatch):
    from tvlab.dashboard import app as A

    panel = pd.DataFrame({"as_of": ["2026-11-26"] * 3})
    monkeypatch.setattr(chain_stubs, "append_ltp_rows", lambda path, rows: panel)
    p = A._ltp_payload(symbols="NIFTY", record=True)
    assert p["recorded"] is True
    assert p["panel_rows"] == 3 and p["panel_days"] == 1


def test_the_panel_payload_reads_what_was_recorded(tmp_path, monkeypatch):
    from tvlab.data.option_chain import append_ltp_rows

    from tvlab.dashboard import app as A

    path = tmp_path / "ltp_features.parquet"
    append_ltp_rows(path, [_ltp_row("NIFTY"),
                           {**_ltp_row("NIFTY"), "as_of": "2026-11-25", "eos": 0.4},
                           {**_ltp_row("BANKNIFTY"), "ok": False, "error": "no chain"}])
    monkeypatch.setattr(A, "_ltp_path", lambda: path)

    p = A._ltp_panel_payload()
    assert p["available"] is True
    assert p["n_rows"] == 3 and p["n_days"] == 2
    assert p["n_symbols"] == 2
    assert p["latest"] == "2026-11-26"
    assert p["focus"] == "BANKNIFTY"          # sorted: BANKNIFTY comes first
    assert len(p["rows"]) == 2                # the latest day only
    assert p["coverage_pct"] == pytest.approx(200 / 3)


def test_an_absent_panel_is_an_absence_not_a_zero(tmp_path, monkeypatch):
    """No panel yet must not render as a table of zeroes."""
    from tvlab.dashboard import app as A

    monkeypatch.setattr(A, "_ltp_path", lambda: tmp_path / "missing.parquet")
    p = A._ltp_panel_payload()
    assert p["available"] is False
    assert "no LTP panel" in p["detail"]
    assert p["rows"] == [] and p["history"] == []


def test_the_chain_panels_read_the_keys_the_api_sends(chain_stubs, script_body):
    from tvlab.dashboard import app as A

    p = A._ltp_payload(symbols="NIFTY")
    body = _fn_body(script_body, "renderLtp")
    used = set(re.findall(r"x\.([a-z_]+)", body))
    assert used <= set(p["rows"][0]), used - set(p["rows"][0])
    # The header line reports coverage and, when it wrote, the panel size.
    for key in ("n_ok", "n_rows", "min_dte", "recorded", "panel_rows", "panel_days"):
        assert key in body


def test_the_three_new_tabs_exist():
    """The tabs live in the markup, not the script - read the page, not the body."""
    html = INDEX.read_text(encoding="utf-8")
    for tab in ("variants", "options", "chain"):
        assert f'data-tab="{tab}"' in html
        assert f'id="pane-{tab}"' in html
    # And the controls the script binds must exist, or boot() throws on a null.
    for el in ("btnVariants", "btnOptions", "btnLtp", "btnLtpRecord",
               "variantPreset", "optStrategy", "ltpSymbols", "ltpMinDte"):
        assert f'id="{el}"' in html, el


# ----------------------------------------------------------- call/put read-out
def _feats(**kw):
    base = {"spot": 24000.0, "res_strike": 24100.0, "sup_strike": 23900.0,
            "eor": 24110.0, "eos": 23890.0, "res_state": "WTT",
            "sup_state": "STRONG", "coa_regime": "BULLISH"}
    base.update(kw)
    return base


def test_a_bullish_chain_names_a_call_and_its_own_invalidation():
    """The leg is not the answer on its own: the trigger and the level that
    disproves it must travel with it, or the read-out is just a direction."""
    from tvlab.data.option_chain import leg_suggestion

    s = leg_suggestion(_feats())
    assert s["action"] == "CALL" and s["leg"] == "CE"
    assert s["status"] == "waiting"          # 24,000 is still below EOR 24,110
    assert s["trigger"] == 24110.0
    assert s["invalidate"] == 23890.0
    assert s["strike"] == 24100.0            # the resistance that has to break
    assert s["trigger_dist_pct"] == pytest.approx(0.46, abs=1e-6)
    assert "not a tested edge" in s["note"]


def test_the_same_row_one_tick_past_eor_is_triggered():
    from tvlab.data.option_chain import leg_suggestion

    assert leg_suggestion(_feats(spot=24120.0))["status"] == "triggered"


def test_a_bearish_chain_names_a_put_below_eos():
    from tvlab.data.option_chain import leg_suggestion

    s = leg_suggestion(_feats(coa_regime="BEARISH", sup_state="WTB",
                              res_state="STRONG", spot=23950.0))
    assert s["action"] == "PUT" and s["leg"] == "PE"
    assert s["status"] == "waiting"          # 23,950 is still above EOS 23,890
    assert s["invalidate"] == 24110.0
    bear = _feats(coa_regime="BEARISH", spot=23800.0)
    assert leg_suggestion(bear)["status"] == "triggered"


@pytest.mark.parametrize("regime", ["RANGE_BOUND", "MIXED", "coa", None])
def test_only_a_directional_regime_names_a_leg(regime):
    from tvlab.data.option_chain import leg_suggestion

    s = leg_suggestion(_feats(coa_regime=regime))
    assert s["action"] == "WAIT" and s["leg"] is None
    assert s["why"], "a WAIT must say why it is not a leg"


def test_a_bullish_row_without_an_eor_is_not_a_call():
    """The cheap wrong answer is falling back to the wall strike as the trigger."""
    from tvlab.data.option_chain import leg_suggestion

    s = leg_suggestion(_feats(eor=None))
    assert s["action"] == "WAIT" and s["leg"] is None
    assert "EOR" in s["why"]


def test_no_chain_row_is_no_setup_not_a_wait_signal():
    from tvlab.data.option_chain import leg_suggestion

    s = leg_suggestion(None)
    assert s["action"] == "WAIT"
    assert s["status"] == "no setup"


def test_a_failed_row_carries_no_suggestion(chain_stubs, monkeypatch):
    """A chain that did not load is not a reason to be flat, nor a call."""
    from tvlab.dashboard import app as A

    monkeypatch.setattr(chain_stubs, "snapshot_ltp",
                        lambda http, sym, **kw: {**_ltp_row(sym), "ok": False,
                                                 "error": "no chain", "spot": None})
    p = A._ltp_payload(symbols="NIFTY")
    assert p["rows"][0]["suggestion"]["status"] == "no setup"


def test_the_read_out_never_grows_the_forward_collected_schema():
    """Derived on read. In the panel it would make every existing parquet
    unreadable, because ``load_ltp_panel`` demands every column."""
    from tvlab.data.option_chain import LTP_SNAPSHOT_COLUMNS

    assert "suggestion" not in LTP_SNAPSHOT_COLUMNS


def test_the_suggestion_panel_reads_the_keys_the_api_sends(chain_stubs, script_body):
    from tvlab.dashboard import app as A

    p = A._ltp_payload(symbols="NIFTY")
    body = _fn_body(script_body, "renderSuggest")
    keys = set(p["rows"][0]["suggestion"])
    for key in ("action", "leg", "status", "trigger", "trigger_dist_pct",
                "invalidate", "strike", "why", "note"):
        assert key in keys, key
        assert f".{key}" in body, key
