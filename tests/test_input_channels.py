"""Default public input channels: resolution, presentation, execution path.

Normal operation opens Crossref, Wikipedia, arXiv and general Web search
by default; an explicit provider list narrows the set. No test here makes
a real external request: transports are mocked and Web discovery is faked.
"""
import asyncio
import sys

import httpx
import pytest

from eva import __main__ as entry
from eva.cognition import session, session_prompt
from eva.daily import Daily, resolve_input_channels
from eva.research import browser_web as web, public_lane as lane
from test_daily_desktop import SAMPLE, response, workspace

ALL = ("Crossref", "Wikipedia", "arXiv", "Web")


def test_default_channels_open_every_provider_with_duckduckgo():
    providers, frontend = resolve_input_channels()
    assert providers == ALL == lane.DEFAULT_PROVIDERS
    assert frontend == web.DUCKDUCKGO == lane.DEFAULT_WEB_FRONTEND
    # The three public-material providers are all in the default set.
    assert {"Crossref", "Wikipedia", "arXiv"} <= set(providers)


def test_explicit_provider_list_narrows_and_wins():
    providers, frontend = resolve_input_channels(["Wikipedia"])
    assert providers == ("Wikipedia",) and frontend is None
    providers, frontend = resolve_input_channels(
        ["Crossref", "Wikipedia", "arXiv"])
    assert providers == ("Crossref", "Wikipedia", "arXiv")
    assert frontend is None


def test_explicit_web_without_frontend_defaults_to_duckduckgo():
    providers, frontend = resolve_input_channels(["Crossref", "Web"])
    assert providers == ("Crossref", "Web") and frontend == web.DUCKDUCKGO
    providers, frontend = resolve_input_channels(
        ["Crossref", "Web"], "https://authorized-search.example.org/search")
    assert frontend == "https://authorized-search.example.org/search"


def test_invalid_channel_combinations_are_refused():
    with pytest.raises(ValueError):
        resolve_input_channels(["Web"])  # Web needs a public seed provider
    with pytest.raises(ValueError):
        resolve_input_channels(["Crossref"], web.WIBY)  # frontend without Web
    with pytest.raises(ValueError):
        resolve_input_channels(["Unknown"])
    with pytest.raises(ValueError):
        resolve_input_channels(["Crossref", "Web"], "https://wiby.me/search")


def test_daily_defaults_and_explicit_narrowing(tmp_path):
    daily = Daily(workspace(tmp_path))
    assert daily.public_providers == ALL
    assert daily.web_frontend == web.DUCKDUCKGO
    (tmp_path / "narrowed").mkdir()
    narrowed = Daily(tmp_path / "narrowed", public_providers=["Crossref"])
    assert narrowed.public_providers == ("Crossref",)
    assert narrowed.web_frontend is None


def test_cli_defaults_leave_channels_to_resolution(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eva", "--daily", "--public-research"])
    args = entry.arguments()
    assert args.public_research and args.public_provider is None
    assert args.web_frontend is None
    providers, frontend = resolve_input_channels(
        args.public_provider, args.web_frontend)
    assert providers == ALL and frontend == web.DUCKDUCKGO
    monkeypatch.setattr(sys, "argv", ["eva", "--daily", "--public-research",
                                      "--public-provider", "Wikipedia"])
    args = entry.arguments()
    assert resolve_input_channels(args.public_provider,
                                  args.web_frontend) == (("Wikipedia",), None)


def test_guide_presents_channels_as_choices_with_meanings():
    guide = session_prompt.input_channels_guide(ALL)
    for name in ALL:
        assert name in guide
        assert session_prompt.INPUT_CHANNEL_MEANINGS[name] in guide
    # Choice, separation and the root principle travel with the freedom.
    assert "選択肢" in guide and "自分で選び" in guide
    assert "公開資料レーンの検索語は公開資料由来のみ" in guide and "pc_operate経由の検索は対象外" in guide
    assert "人を助け、ともに歩む" in guide
    narrowed = session_prompt.input_channels_guide(["Crossref"])
    assert "Crossref" in narrowed and "arXiv" not in narrowed
    assert "Web" not in narrowed


def test_guide_reaches_session_instructions():
    packet = {"current_eva": {"public_research": {
        "session_state": "available", "providers_configured": list(ALL)}}}
    preview = session._preview_reason_instructions(
        ["recall", "wait"], packet, comparing=False, fresh_attachment=False)
    assert "入力経路は選択肢" in preview and "arXiv" in preview
    bare = session._preview_reason_instructions(
        ["recall", "wait"], {}, comparing=False, fresh_attachment=False)
    assert "入力経路は選択肢" not in bare
    completion = session_prompt.completion_instructions(
        "public", packet, comparing=False, attachment=False)
    assert "入力経路は選択肢" in completion and "Wikipedia" in completion


def test_default_selection_reaches_every_provider(tmp_path, monkeypatch):
    """Selection -> permission file -> per-provider step, all offline."""
    async def run():
        daily = Daily(workspace(tmp_path), authorize_public=True)
        daily.permit(True)
        grant = lane.read(daily.public / "permission.json")
        assert grant["providers"] == list(ALL)

        def handle(request):
            host = request.url.host
            if host == "api.crossref.org":
                return response(SAMPLE[:1])
            if host in ("en.wikipedia.org", "ja.wikipedia.org"):
                return httpx.Response(200, json={"query": {"pages": [
                    {"pageid": 123, "title": "River sediment",
                     "extract": "River sediment is material carried by "
                                "flowing water and deposited downstream."}]}})
            if host == "export.arxiv.org":
                return httpx.Response(
                    200, headers={"content-type": "application/atom+xml"},
                    text='<?xml version="1.0" encoding="UTF-8"?>'
                         '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
                         "<id>http://arxiv.org/abs/2401.01234v1</id>"
                         "<title>River sediment transport</title>"
                         "<summary>We model sediment transport in rivers "
                         "under varying discharge conditions.</summary>"
                         "</entry></feed>")
            raise AssertionError(f"unexpected host {host}")

        seen_frontends = []

        async def discover(frontend, query, permitted, **_kwargs):
            seen_frontends.append((frontend, query))
            assert permitted()
            return [("https://www.iana.org/help/example-domains",
                     "Example domains",
                     "Public text about example domains. " * 5)]

        monkeypatch.setattr(web, "discover", discover)
        async with httpx.AsyncClient(
                transport=httpx.MockTransport(handle)) as http:
            for provider in ALL:
                await lane.step(daily.public, http, daily.epoch, clock=lambda: 1000,
                                provider=provider, web_frontend=daily.web_frontend)
        for provider in ALL:
            state = lane.read(lane.provider_state(daily.public, provider))
            sources = [row for batch in state.get("batches", [])
                       for row in batch["sources"]]
            assert sources and all(row["provider"] == provider
                                   for row in sources), provider
        # Web ran against the default frontend with a public-derived query.
        assert seen_frontends and seen_frontends[0][0] == web.DUCKDUCKGO
        assert "river" in seen_frontends[0][1]
    asyncio.run(run())


def test_wikipedia_requests_carry_contact_user_agent(monkeypatch):
    """Wikimedia 403s API clients without contact info in the User-Agent."""
    monkeypatch.delenv("EVA_WIKIMEDIA_CONTACT", raising=False)
    assert lane.DEFAULT_CONTACT in lane.user_agent()
    monkeypatch.setenv("EVA_WIKIMEDIA_CONTACT", "owner@example.org")
    assert "owner@example.org" in lane.user_agent()
    monkeypatch.setenv("EVA_WIKIMEDIA_CONTACT", "bad (contact) <x>")
    assert lane.DEFAULT_CONTACT in lane.user_agent()
    monkeypatch.delenv("EVA_WIKIMEDIA_CONTACT")

    seen = {}

    def handle(request):
        seen.update(request.headers)
        return httpx.Response(200, json={"query": {"pages": [
            {"pageid": 7, "title": "River",
             "extract": "A river is a natural flowing watercourse."}]}})

    async def run():
        async with httpx.AsyncClient(
                transport=httpx.MockTransport(handle)) as http:
            rows = await lane.catalogue(http, query=None,
                                        permitted=lambda: True,
                                        provider="Wikipedia")
        assert rows and rows[0]["provider"] == "Wikipedia"
    asyncio.run(run())
    assert lane.DEFAULT_CONTACT in seen["user-agent"]
    assert seen["api-user-agent"] == seen["user-agent"]


def test_setup_installs_web_browser_dependency_by_default():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "work" / "EVA"
    setup = (root / "Setup-Daily.ps1").read_text(encoding="utf-8")
    assert '".[test,web-browser]"' in setup
    assert "NoWebBrowser" in setup
    start = (root / "Start-Daily.ps1").read_text(encoding="utf-8")
    assert "playwright" in start and "Setup-Daily.ps1" in start
