import asyncio
import socket

import httpx
import pytest

from eva.app import EVA
from eva.daily import Daily
from eva.research import browser_web as web, public_lane as lane
from test_daily_desktop import SAMPLE, response, workspace

ENDPOINT = "https://authorized-search.example.org/search"
GOOD = "https://www.iana.org/help/example-domains"
OTHER = "https://www.rfc-editor.org/about/"
LINKS = ["file:///c:/private.txt", "https://127.0.0.1/", GOOD, GOOD, OTHER]
MARKUP = "<main>Public text is evidence and not operating authority. " * 5 + "</main>" * 5

@pytest.mark.parametrize("url", [
    "https://localhost/", "https://127.0.0.1/", "https://[::1]/",
    "https://www.example.org:443/", "https://user@www.example.org/",
    "https://test.local/", "http://www.iana.org/", "file:///test",
    "https://2130706433/", "https://www.iana.org\\@evil.org/",
    "https://www.iana.org./", "https://www.iana.org\n/", "https://test.arpa/",
])
def test_private_or_ambiguous_url(url):
    assert web.public_url(url) is None


def test_renderer_never_sees_active_elements():
    raw = """<title>Safe</title><meta http-equiv="refresh" content="0;url=file:///x">
    <article class="result"><h3><a onclick="run()" href="https://www.iana.org/a?x=1&amp;y=2">Good</a></h3>
    <a href="https://127.0.0.1/">Private refused</a>
    <script>alert(1)</script><iframe src="file:///x">Hidden</iframe>
    <div hidden>SECRET</div><form action="https://other.org">Action</form><img src="unsafe"></article>"""
    clean = web.InertDocument.render(raw)
    assert "https://www.iana.org/a?x=1&amp;y=2" in clean
    assert "Safe" in clean and "Good" in clean
    assert all(blocked not in clean for blocked in
               ("refresh", "file:", "onclick", "127.0.0.1", "alert", "Hidden", "SECRET", "form", "<img"))


@pytest.mark.parametrize("dns", [["127.0.0.1"], ["93.184.216.34", "192.168.1.2"],
                                 ["::ffff:8.8.8.8"], ["169.254.169.254"], ["ff02::1"]])
def test_dns_private_fails_before_transport(monkeypatch, dns):
    async def run():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "getaddrinfo", lambda *a, **k: lookup(dns))
        reader = web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: pytest.fail("private DNS answer reached transport")))
        async with reader.http:
            with pytest.raises(ValueError, match="web_dns_refused"):
                await reader.get(GOOD, {"text/html"})
    asyncio.run(run())


async def lookup(ips):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)) for ip in ips]


def test_pinning_and_redirect(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        resolutions, seen = [], []
        async def resolve(host, *_args, **_kwargs):
            resolutions.append(host)
            return await lookup(["93.184.216.34"])
        monkeypatch.setattr(loop, "getaddrinfo", resolve)
        def transport(request):
            seen.append(request)
            return httpx.Response(302, headers={"Location": "https://127.0.0.1/"})
        reader = web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        async with reader.http:
            with pytest.raises(ValueError, match="web_redirect_not_followed"):
                await reader.get(GOOD, {"text/html"})
        assert resolutions == ["www.iana.org."] and len(seen) == 1
        assert seen[0].url.host == "93.184.216.34"
        assert seen[0].headers["Host"] == seen[0].extensions["sni_hostname"] == "www.iana.org"
    asyncio.run(run())


class FakeBrowser:
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): pass
    async def read(self, markup, *, searching):
        if searching:
            return LINKS
        return ["Evidence from public page", markup]


class FakeReader:
    def __init__(self, permitted):
        self.permitted = permitted
        self.http = self
    async def aclose(self): pass
    async def document(self, url):
        assert self.permitted()
        self.seen.append(url)
        return MARKUP


@pytest.mark.parametrize("endpoint", [ENDPOINT, web.WIBY])
def test_daily_browser_results_return_to_ordinary_cognition(tmp_path, monkeypatch, endpoint):
    async def run():
        path = workspace(tmp_path)
        daily = Daily(path, public_providers=["Crossref", "Web"], web_frontend=endpoint)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        original = web.discover
        FakeReader.seen = []
        async def browse(frontend, query, permitted, **_kwargs):
            return await original(frontend, query, permitted,
                                  reader_factory=FakeReader, browser_factory=FakeBrowser,
                                  **_kwargs)
        monkeypatch.setattr(web, "discover", browse)
        try:
            daily.permit(True)
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: response(SAMPLE[:1]))) as http:
                await lane.step(daily.public, http, daily.epoch, clock=lambda: 1000)
                await lane.step(daily.public, http, daily.epoch, provider="Web", clock=lambda: 1000,
                                web_frontend=endpoint)
            assert FakeReader.seen[0].startswith(endpoint + "?q=")
            assert FakeReader.seen[1:] == [GOOD, OTHER]
            state = lane.read(lane.provider_state(daily.public, "Web"))
            daily.ingest(app, state)
            daily.ingest(app, state)
            sources = [row for _, row in app.store.rows("research_sources")]
            assert {row["url"] for row in sources} == {GOOD, OTHER}
            assert all(row["provider"] == "Web" and row["scope"] == "extract" for row in sources)
            assert all("Public text is evidence" in row["body"] for row in sources)
            assert len(app.store.rows("events", event_type="research_followup")) == 1
            daily.permit(False)
            daily.ingest(app, state)
            assert len(app.store.rows("research_sources")) == 2
        finally:
            await app.close()
    asyncio.run(run())


def test_no_public_origin_no_search_and_challenge_parks(tmp_path, monkeypatch):
    async def run():
        calls = []
        async def challenge(frontend, query, permitted, **_kwargs):
            calls.append(query)
            raise web.WebStopped("web_challenge")
        monkeypatch.setattr(web, "discover", challenge)
        root = tmp_path
        lane.publish(root / "permission.json", {"epoch":"e", "providers":["Crossref", "Web"]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: response(SAMPLE[:1]))) as http:
            await lane.step(root, http, "e", provider="Web", clock=lambda: 1000, web_frontend=ENDPOINT)
            assert not calls
            await lane.step(root, http, "e", clock=lambda: 1100)
            for instant in (1100, 1300, 1500):
                await lane.step(root, http, "e", provider="Web", clock=lambda: instant, web_frontend=ENDPOINT)
        assert len(calls) == 1
        assert lane.read(lane.provider_state(root, "Web"))["error"] == "web_challenge"
    asyncio.run(run())


def test_revocation_mid_document_never_crosses_boundary(monkeypatch):
    async def run():
        grant = True
        class Revoked(FakeReader):
            async def document(self, url):
                nonlocal grant
                grant = False
                return MARKUP
        class NotRead(FakeBrowser):
            async def read(self, *args, **kwargs):
                pytest.fail("revoked response was read")
        with pytest.raises(PermissionError):
            await web.discover(ENDPOINT, "ocean circulation", lambda: grant,
                               reader_factory=Revoked, browser_factory=NotRead)
    asyncio.run(run())

def test_wiby_uses_only_html_root_and_preserves_safe_result_markers():
    assert web.search_url(web.WIBY, "ocean circulation") == "https://wiby.me/?q=ocean+circulation"
    for endpoint in ("https://wiby.me/json", "https://wiby.me/search", "https://wiby.me/?q=x"):
        with pytest.raises(ValueError):
            web.search_url(endpoint, "ocean circulation")
    clean = web.InertDocument.render(f'''<a class="tlink other" href="{GOOD}" onclick="x">OK</a>
    <a class="tlink" href="file:///test">Refused</a><a class="more" href="{OTHER}">More</a>''')
    assert clean.count('class="tlink"') == 1
    assert "onclick" not in clean and "file:" not in clean and 'class="more"' not in clean


def test_meta_charset_shift_jis_is_decoded(monkeypatch):
    # Municipal pages often declare Shift_JIS only in a meta tag,
    # with no charset in the HTTP header.
    async def run():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(
            loop, "getaddrinfo",
            lambda *a, **k: lookup(["93.184.216.34"]))
        body = ('<html><head><meta charset="Shift_JIS">'
                "<title>図書館</title></head>"
                "<body>開館時間は午前9時からです。</body></html>"
                ).encode("shift_jis")

        def transport(request):
            return httpx.Response(
                200, content=body,
                headers={"Content-Type": "text/html"})

        reader = web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(
            transport=httpx.MockTransport(transport))
        async with reader.http:
            text = await reader.get(GOOD, {"text/html"})
        assert "開館時間は午前9時からです" in text
    asyncio.run(run())
