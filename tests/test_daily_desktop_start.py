"""Desktop start must stay equivalent to the normal daily start.

The mascot launcher previously narrowed public research to Crossref+Web,
had no way to pass the evaluation root / self-rewrite root, and let the
AivisSpeech speaker fall back silently when the old voice.json was not
where the speech code guessed. These tests pin the wiring; PowerShell
itself is exercised on the owner's Windows machine.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eva.cognition import dialogue_web
from eva.perception import aivis

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = (ROOT / "Start-Desktop-EVA.ps1").read_text(encoding="utf-8")


def test_desktop_start_passes_daily_wiring_through():
    for parameter in ("$EvaluationRoot", "$SelfRewriteRoot", "$EvaluationInbox",
                      "$MetaApproval", "$MetaSigner", "$PublicProvider", "$WebFrontend"):
        assert parameter in DESKTOP, parameter
        assert f"$dailyOptions.{parameter[1:]}" in DESKTOP, parameter
    # Provisioned deployment defaults, with explicit opt-outs.
    assert "Test-ProvisionedEvaluationRoot 'D:\\EVA\\EVA-Eval'" in DESKTOP
    assert "'public\\issuer.pub.hex'" in DESKTOP
    assert "$NoEvaluation" in DESKTOP and "$NoSelfRewrite" in DESKTOP
    assert "EVA_PROFILE" in DESKTOP
    assert "EVA_EVALUATION_ROOT" in DESKTOP
    assert "EVA_SELF_REWRITE_ROOT" in DESKTOP


def test_desktop_start_opens_all_public_providers_like_daily():
    # -PublicResearch alone opens Crossref, Wikipedia, arXiv and Web in
    # Start-Daily.ps1; the desktop launcher must not narrow that set.
    assert "-PublicProvider Crossref,Web" not in DESKTOP
    assert "-WebFrontend 'https://wiby.me/'" not in DESKTOP
    assert "@dailyOptions -PublicResearch" in DESKTOP
    assert "Crossref,Wikipedia,arXiv,Web" in DESKTOP


def test_desktop_start_resolves_old_voice_and_fails_loudly():
    assert "EVA_AIVIS_VOICE_CONFIG" in DESKTOP
    assert "EVA-Mascot-v3.2" in DESKTOP and "EVA-Mascot-v3.1" in DESKTOP
    assert "voice.json" in DESKTOP
    # Redirected Downloads folders are honoured, and a missing old config
    # stops startup instead of speaking in a different voice.
    assert "User Shell Folders" in DESKTOP
    assert "$AllowDefaultVoice" in DESKTOP
    assert "Old mascot voice.json not found" in DESKTOP
    assert "$env:EVA_DESKTOP_SPEECH = \"aivis\"" in DESKTOP


def test_explicit_voice_config_wins_over_downloads_guess(tmp_path):
    downloads = tmp_path / "Downloads/EVA-Mascot-v3.2"
    downloads.mkdir(parents=True)
    (downloads / "voice.json").write_text('{"speaker": 11}', encoding="utf-8")
    explicit = tmp_path / "elsewhere" / "voice.json"
    explicit.parent.mkdir()
    explicit.write_text('{"speaker": 1878365379, "speedScale": 1.1}', encoding="utf-8")
    config = aivis.mascot_voice(
        tmp_path, environ={"EVA_AIVIS_VOICE_CONFIG": str(explicit)})
    assert config == {"speaker": 1878365379, "speedScale": 1.1}
    assert aivis.style([{"styles": [{"id": 11}, {"id": 1878365379}]}], config) == 1878365379
    # The old files are read-only inputs.
    assert json.loads(explicit.read_text(encoding="utf-8"))["speaker"] == 1878365379


def test_missing_explicit_voice_config_is_an_error_not_a_fallback(tmp_path):
    with pytest.raises(ValueError):
        aivis.mascot_voice(
            tmp_path,
            environ={"EVA_AIVIS_VOICE_CONFIG": str(tmp_path / "missing" / "voice.json")})


def test_v31_voice_config_is_inherited_when_v32_has_none(tmp_path):
    # The owner's layout: v3.2 exists without voice.json, v3.1 holds it.
    (tmp_path / "Downloads/EVA-Mascot-v3.2").mkdir(parents=True)
    old = tmp_path / "Downloads/EVA-Mascot-v3.1"
    old.mkdir(parents=True)
    (old / "voice.json").write_text('{"speaker": 1878365379}', encoding="utf-8")
    assert aivis.mascot_voice(tmp_path, environ={}) == {"speaker": 1878365379}


def _app(*, inbox, protected_training):
    return SimpleNamespace(
        daily=SimpleNamespace(web_frontend="https://wiby.me/", inbox=inbox,
                              protected_training=protected_training),
        closed=False,
        store=SimpleNamespace(get=lambda *a: {"enabled": True}),
    )


def test_public_lookup_stays_on_with_evaluation_inbox():
    # Evaluation supply is normal operation; connecting it must not turn
    # dialogue public lookup off. Protected training remains excluded.
    assert dialogue_web.permitted(_app(inbox=object(), protected_training=None))
    assert not dialogue_web.permitted(_app(inbox=None, protected_training=object()))
    assert dialogue_web.permitted(_app(inbox=None, protected_training=None))
