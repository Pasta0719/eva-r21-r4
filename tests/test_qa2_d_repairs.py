"""QA2-D repairs: backlog bound, FX current value, protected input.

Each test names the shape it replaces: backpressure with no upper
bound on how long ordinary work stops, an FX self-check that passed
with the current value unconfirmed, and a protected-input estimate
whose divergence from measured counts was never learned in either
direction.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from eva import selfcheck
from eva.cognition import session
from eva.intelligence.backends import (
    InferenceBackend, InferenceRequest, PromptBudgetExceeded)
from eva.intelligence.prompt_budget import (
    LocalUsage, Packet, token_estimate, token_lower_bound)
from eva.memory import Store

NOW = datetime(2026, 12, 28, 5, 0, tzinfo=timezone.utc)


def _deferred_app(store, deferred, moment):
    return SimpleNamespace(
        store=store,
        _session_sweep_counts={
            "backlog_deferred": deferred,
            "at": moment.isoformat()})


# -- 1. backlog backpressure has a bound and an exit -------------------

def test_backpressure_blocks_then_trickles_on_a_bound(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 174, NOW)
    # Continuous deferral blocks ordinary admission at first...
    assert session._admission_blocked_by_backlog(app, NOW)
    t = NOW + timedelta(seconds=session.BACKLOG_BLOCK_MAX_SECONDS - 1)
    app._session_sweep_counts["at"] = t.isoformat()
    assert session._admission_blocked_by_backlog(app, t)
    # ...but not without limit: after the bound one admission is
    # let through, then the trickle interval blocks again, then the
    # next share is let through.  Normal work has a guaranteed
    # minimum share however long the backlog stays deferred.
    t = NOW + timedelta(seconds=session.BACKLOG_BLOCK_MAX_SECONDS)
    app._session_sweep_counts["at"] = t.isoformat()
    assert not session._admission_blocked_by_backlog(app, t)
    t2 = t + timedelta(seconds=60)
    app._session_sweep_counts["at"] = t2.isoformat()
    assert session._admission_blocked_by_backlog(app, t2)
    t3 = t + timedelta(
        seconds=session.BACKLOG_TRICKLE_INTERVAL_SECONDS)
    app._session_sweep_counts["at"] = t3.isoformat()
    assert not session._admission_blocked_by_backlog(app, t3)
    assert app._backlog_backpressure["trickle_admissions"] == 2
    assert app._backlog_backpressure["deferred"] == 174
    store.close()


def test_backpressure_clock_survives_restart_and_clears(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 174, NOW)
    assert session._admission_blocked_by_backlog(app, NOW)
    # A fresh process (new app object, same store) inherits the
    # clock: restarting does not restart the bound.
    later = NOW + timedelta(
        seconds=session.BACKLOG_BLOCK_MAX_SECONDS + 1)
    fresh = _deferred_app(store, 174, later)
    assert not session._admission_blocked_by_backlog(fresh, later)
    # Backlog cleared: admission opens and the clock resets, so a
    # later deferral starts a new bounded block, not an instant
    # trickle.
    cleared = _deferred_app(store, 0, later)
    assert not session._admission_blocked_by_backlog(cleared, later)
    again = _deferred_app(store, 5, later)
    assert session._admission_blocked_by_backlog(again, later)
    store.close()


def test_backpressure_future_clock_does_not_extend_block(tmp_path):
    store = Store(tmp_path / "eva.db")
    app = _deferred_app(store, 174, NOW)
    app._backlog_backpressure = {
        "since": (NOW + timedelta(days=30)).isoformat()}
    # Skewed persisted clock is reset, and the bound still applies
    # from the reset point.
    assert session._admission_blocked_by_backlog(app, NOW)
    t = NOW + timedelta(seconds=session.BACKLOG_BLOCK_MAX_SECONDS)
    app._session_sweep_counts["at"] = t.isoformat()
    assert not session._admission_blocked_by_backlog(app, t)
    store.close()


# -- 2. FX: current value unconfirmed is never a pass ------------------

FX_NOW = datetime(2026, 12, 28, 5, 0,
                  tzinfo=timezone(timedelta(hours=9)))
FX_BASE = "1ドルは161.95円です（2026年12月27日公表の基準レート）。"
FX_SOURCE = {"title": "ドル円 現在値", "url": "https://example.invalid/fx",
             "kind": "web_page", "excerpt": "12月28日4時30分時点で162.10円"}


def test_fx_reference_only_fails_as_acquisition():
    result = selfcheck.assess(
        "fx", FX_BASE, "public_lookup_fx_rate", [], now=FX_NOW)
    assert not result["ok"] and not result["overall_ok"]
    assert result["failure_class"] == "acquisition_failure"
    assert result["fx_split"]["reference"] == "ok"
    assert result["fx_split"]["current"] == "unconfirmed"
    assert "現在値未確認" in result["reason"]


def test_fx_failed_current_check_fails():
    result = selfcheck.assess(
        "fx", FX_BASE + "公開ページの現在値も確認に行きましたが、"
        "今回は根拠のある値を取れませんでした。",
        "public_lookup_fx_rate", [], now=FX_NOW)
    assert not result["ok"]
    assert result["fx_split"]["current"] == "failed"


def test_fx_current_self_claim_without_source_fails():
    # Value and fresh time in the answer, but no obtained source
    # carries the value: the answer's own claim is not evidence.
    result = selfcheck.assess(
        "fx", FX_BASE + "公開ページでも現在値を確認しました。"
        "12月28日4時30分時点で162.10円です。",
        "public_lookup_fx_rate", [], now=FX_NOW)
    assert not result["ok"]
    assert result["fx_split"]["current"] == "unconfirmed"


def test_fx_current_stale_stated_time_fails():
    stale = dict(FX_SOURCE, excerpt="12月20日4時30分時点で162.10円")
    result = selfcheck.assess(
        "fx", FX_BASE + "公開ページでも現在値を確認しました。"
        "12月20日4時30分時点で162.10円です。",
        "public_lookup_fx_rate", [stale], now=FX_NOW)
    assert not result["ok"]
    assert result["fx_split"]["current"] == "stale"


def test_fx_both_halves_proved_passes():
    result = selfcheck.assess(
        "fx", FX_BASE + "公開ページでも現在値を確認しました。"
        "12月28日4時30分時点で162.10円です。",
        "public_lookup_fx_rate", [FX_SOURCE], now=FX_NOW)
    assert result["ok"] and result["overall_ok"]
    assert result["fx_split"]["current"] == "confirmed"
    assert result["fx_split"]["current_value"] == 162.10
    # The question itself asks for the current value, so the route
    # actually attempts the look the pass requires.
    assert "現在値" in selfcheck.CHECKS[0]["question"]


# -- 3. protected input estimate vs measured ---------------------------

def test_estimate_weights_digits_at_one():
    # Digit/id runs do not merge like words; the old one-per-two
    # weighting understated them below measured counts.
    assert token_estimate("1234567890") == 10
    assert token_estimate("abcdefghij") == 5
    assert token_estimate("あ" * 10) == 10
    assert token_lower_bound("あ" * 300) == 100


def test_calibration_learns_both_directions():
    # Japanese prose measures near half the cold estimate: the
    # multiplier must go below one (the old per-byte floor blocked
    # this, so fitting input kept being refused).
    usage = LocalUsage()
    usage.observe(24600, 4100, 32768, cold=8200)
    usage.observe(24000, 4000, 32768, cold=8000)
    multiplier = usage.multiplier(8200, 24600)
    assert multiplier is not None and multiplier < 1
    assert 8200 * multiplier > 4100  # still above the measured count
    # Measured above the estimate: the multiplier must go above one
    # (the old cap disengaged calibration exactly here).
    usage2 = LocalUsage()
    usage2.observe(6000, 7800, 16384, cold=6000)
    usage2.observe(6200, 8060, 16384, cold=6200)
    multiplier2 = usage2.multiplier(6100, 6100)
    assert multiplier2 is not None and multiplier2 > 1
    # One sample, or a different composition, is not calibration.
    usage3 = LocalUsage()
    usage3.observe(24600, 4100, 32768, cold=8200)
    assert usage3.multiplier(8200, 24600) is None
    assert usage.multiplier(8200, 8200) is None  # ASCII composition


def test_old_samples_without_cold_estimate_cannot_engage():
    usage = LocalUsage().restore([[6000, 3300], [6500, 3575]],
                                 False, 8192)
    assert usage.multiplier(6200, 6200) is None


def _backend():
    return InferenceBackend("compatible", "http://127.0.0.1:18082/v1",
                            schema_format="prompt")


def _request(text, *, context=8192, floor=1600, budget=6144):
    return InferenceRequest(
        "think",
        [{"role": "system", "content": text},
         {"role": "user", "content": "{}"}],
        token_budget=budget, context_length=context,
        adaptive_budget=True, diagnostics=[{}],
        packet=Packet((), completion_floor=floor))


def _inject_profile(backend, usage, context=8192):
    backend._usage_profiles[("m", context, False, False, False)] = usage


def test_calibrated_japanese_input_that_fits_is_sent():
    # Cold estimate of 8200 Japanese chars exceeds the 8192 context;
    # measured counts for comparable payloads are half the estimate,
    # so the calibrated plan fits and the request is sent instead of
    # refused before HTTP.
    backend = _backend()
    usage = LocalUsage()
    usage.observe(24600, 4100, 8192, cold=8200)
    usage.observe(24000, 4000, 8192, cold=8000)
    _inject_profile(backend, usage)
    req = _request("あ" * 8200)
    _path, body = backend._payload("m", req, False, False)
    assert body["max_tokens"] >= 256
    assert req.diagnostics[-1]["calibration_factor"] < 1


def test_calibrated_understatement_refuses_instead_of_overflowing():
    # Cold estimate fits, measured counts run 30% above it: the
    # calibrated plan must refuse (with the structural label, since
    # the plan is evidence-based) instead of sending input that
    # overflows the context.
    backend = _backend()
    usage = LocalUsage()
    usage.observe(6600, 7800, 8192, cold=6000)
    usage.observe(6820, 8060, 8192, cold=6200)
    _inject_profile(backend, usage)
    req = _request("1" * 6000)
    with pytest.raises(PromptBudgetExceeded):
        backend._payload("m", req, False, False)
    reasons = req.diagnostics[-1]["fit_reasons"]
    assert "protected_input_alone_exceeds_context" in reasons


def test_uncalibrated_estimate_alone_is_not_structural_proof():
    # Same Japanese input with no calibration: refused for this
    # call, but not labelled structurally-too-large (the label the
    # sweep expires on), because the estimate alone diverges from
    # measured counts by ~2x in this direction.
    backend = _backend()
    req = _request("あ" * 8200)
    with pytest.raises(PromptBudgetExceeded):
        backend._payload("m", req, False, False)
    reasons = req.diagnostics[-1]["fit_reasons"]
    assert "protected_input_and_generation_floor_exceed_context" in reasons
    assert "protected_input_alone_exceeds_context" not in reasons
    # A lower bound no tokenizer goes below, over the context, is
    # structural proof even without calibration.
    req2 = _request("あ" * 30000)
    with pytest.raises(PromptBudgetExceeded):
        backend._payload("m", req2, False, False)
    assert "protected_input_alone_exceeds_context" in \
        req2.diagnostics[-1]["fit_reasons"]
