"""General Web search through the dedicated Edge profile, headless.

This is the conversation lookup's main search route: the owner asked
for a search as broad as a person searching in a browser, without
paying for a search API and without an API key.  EVA therefore opens
Bing in its own dedicated Edge profile (the same profile directory
``pc.present_search`` uses, never the owner's everyday browser),
reads the organic result list, then opens several candidate pages
and reads their body text.  Answers are never built from result
snippets alone.

Guard relaxation, stated plainly: Bing's robots.txt disallows
automated reading of its search path, and candidate pages are read
by a real browser instead of the guarded ``Reader``, so neither the
search page nor the candidate pages get a robots.txt check, the
``EVA-Public-Reader`` user agent, or DNS pinning.  That is a
deliberate relaxation of the previous fetching conditions, taken so
conversation search reaches the pages a person would reach (official
sites, facilities, product pages).  What is *not* relaxed:

- the query is the already-guarded public search terms; private
  context never enters it (that guard lives in dialogue_web);
- only public HTTPS pages are opened as candidates, subresource
  requests to non-public hosts are aborted, and downloads and
  permissions stay off;
- a login screen, a human-check page, or a 429 stops this route
  with a reason code and the caller falls back to the guarded
  chain (Japanese Wikipedia API, then Wiby) instead of pushing on;
- frequency is capped in-process: one Edge search at a time, a
  minimum interval between searches (so paraphrase variants of one
  investigation do not re-hit Bing), and a cooldown after Bing
  stops us.

No stealth measures are used: no user-agent spoofing, no
automation-flag hiding, no CAPTCHA solving.  If Bing presents a
human check, this route stops and says so.
"""
from __future__ import annotations

import base64
import html
from html.parser import HTMLParser
import ipaddress
import os
import re
import threading
import time
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

from .browser_web import WebStopped, check, failure_reason, public_url

BING_SEARCH = "https://www.bing.com/search"
BING_HOST = "www.bing.com"
# One investigation, one Bing query: variants tried seconds later by
# the caller hit this interval and fall through to the guarded chain
# instead of re-querying Bing with reworded terms.
MIN_INTERVAL_SECONDS = 12.0
# After Bing stops us (human check, 429, login), do not knock again
# for a while; the guarded chain carries the lookup meanwhile.
STOP_COOLDOWN_SECONDS = 300.0
MAX_CANDIDATES_TRIED = 8
MAX_RESULTS = 4

_STOP_REASONS = {"web_search_challenge", "web_edge_rate_limited",
                 "web_login_required", "web_access_restricted"}


def bing_search_url(query):
    if not isinstance(query, str) or not query.isprintable() \
            or not 1 <= len(query) <= 90:
        raise ValueError("web_search_frontend_or_query_invalid")
    # setlang/cc ask for the Japanese result set a person searching
    # from Japan sees; without them Bing ranks global pages first.
    return BING_SEARCH + "?" + urlencode(
        {"q": query, "setlang": "ja", "cc": "JP"})


def _unwrap_bing_href(href):
    """The public target of a Bing result href, or None.

    Organic results link either directly or through
    ``bing.com/ck/a?...&u=a1<base64url target>``.  The wrapper is
    unwrapped here so only the target page itself is ever opened.
    """
    if not href:
        return None
    absolute = urljoin("https://www.bing.com/", html.unescape(href))
    parsed = urlsplit(absolute)
    if parsed.hostname in {"www.bing.com", "bing.com"}:
        if parsed.path.startswith("/ck/"):
            values = parse_qs(parsed.query).get("u") or []
            token = values[0] if values else ""
            if token.startswith("a1") and len(token) > 2:
                raw = token[2:]
                raw += "=" * (-len(raw) % 4)
                try:
                    target = base64.urlsafe_b64decode(raw).decode(
                        "utf-8", "replace")
                except ValueError:
                    return None
                return public_url(target)
        return None  # Bing-internal link (related searches etc.)
    return public_url(absolute)


class _BingResults(HTMLParser):
    """Organic results: ``li.b_algo`` items' ``h2`` anchors, in order.

    Ads (``li.b_ad``), related-search blocks and the answer modules
    are not ``b_algo`` and never become candidates.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results = []
        self._item_depth = 0
        self._in_heading = False
        self._href = None
        self._title = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "li" and "b_algo" in classes and not self._item_depth:
            self._item_depth = 1
            self._href = None
            self._title = []
            return
        if not self._item_depth:
            return
        if tag == "li":
            self._item_depth += 1
        elif tag == "h2":
            self._in_heading = True
        elif tag == "a" and self._in_heading and self._href is None:
            self._href = attrs.get("href")

    def handle_endtag(self, tag):
        if not self._item_depth:
            return
        if tag == "h2":
            self._in_heading = False
        elif tag == "li":
            self._item_depth -= 1
            if not self._item_depth:
                target = _unwrap_bing_href(self._href)
                title = " ".join("".join(self._title).split())[:250]
                if target:
                    self.results.append((target, title))
                self._href = None
                self._title = []

    def handle_data(self, data):
        if self._item_depth and self._in_heading:
            self._title.append(data)


def bing_result_links(markup):
    """[(url, title)] from a Bing results page, search order kept."""
    parser = _BingResults()
    parser.feed(markup or "")
    parser.close()
    seen = set()
    results = []
    for url, title in parser.results:
        if url not in seen:
            seen.add(url)
            results.append((url, title))
    return results[:12]


_CHALLENGE = re.compile(
    r"captcha|verify (?:that )?you are human|are you a robot|"
    r"unusual traffic|人間であることを確認|ロボットではない|"
    r"自動アクセス|最後のステップ|solve the challenge", re.I)
_LOGIN_PATH = re.compile(
    r"/(?:login|log-in|signin|sign-in|sign_in|auth|oauth|"
    r"account/login)(?:[/?#]|$)", re.I)
_PASSWORD_FIELD = re.compile(
    r"<input\b[^>]*\btype=[\"']?password\b", re.I)


def stop_reason(url, markup, *, has_results=False):
    """Why this page must not be read further, or None.

    A page *about* CAPTCHAs or logins is not a stop: challenge words
    only stop the route when the page carries no readable results,
    the URL itself is a challenge/login endpoint, or a password
    field is presented.  The caller decides per page type.
    """
    parsed = urlsplit(url or "")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if host.startswith(("login.", "accounts.", "auth.")) \
            or _LOGIN_PATH.search(path):
        return "web_login_required"
    if "captcha" in path.lower() or "/challenge" in path.lower():
        return "web_search_challenge"
    body = markup or ""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", body[:50_000],
                            re.I | re.S)
    title = title_match.group(1) if title_match else ""
    if re.search(r"human verification|are you a robot|人間確認|"
                 r"ロボットではない", title, re.I):
        return "web_search_challenge"
    # A password field alone is not a login wall (many public pages
    # carry a sign-in form in the header); a password field on a page
    # that calls itself a login page is.
    if _PASSWORD_FIELD.search(body[:200_000]) and (
            not has_results
            or re.search(r"ログイン|sign[ -]?in|log[ -]?in", title, re.I)):
        return "web_login_required"
    if not has_results and _CHALLENGE.search(body[:200_000]):
        return "web_search_challenge"
    return None


def _request_allowed(url):
    """Subresource guard for the real browser.

    The browser resolves DNS itself (no pinning on this route; see
    the module docstring), but requests to literal private/local
    hosts and non-HTTP(S) schemes are aborted so a candidate page
    cannot turn EVA's browser into a local-network client.
    """
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme in {"data", "blob", "about"}:
        return True
    if parsed.scheme not in {"https", "http"}:
        return False
    host = (parsed.hostname or "").lower()
    if not host or host == "localhost" or host.endswith(
            (".localhost", ".local", ".internal", ".lan", ".home")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True  # a public-looking hostname; browser resolves it
    return ip.is_global and not ip.is_multicast


class EdgeSearchGate:
    """In-process frequency cap: one at a time, spaced, with cooldown."""

    def __init__(self, *, min_interval=MIN_INTERVAL_SECONDS,
                 cooldown=STOP_COOLDOWN_SECONDS, clock=time.monotonic):
        self.min_interval = min_interval
        self.cooldown = cooldown
        self.clock = clock
        self._lock = threading.Lock()
        self._busy = False
        self._last_started = None
        self._cooldown_until = None

    def acquire(self):
        """None when the search may run, else the pacing reason code."""
        with self._lock:
            now = self.clock()
            if self._busy:
                return "web_edge_search_busy"
            if self._cooldown_until is not None and now < self._cooldown_until:
                return "web_edge_search_cooldown"
            if self._last_started is not None \
                    and now - self._last_started < self.min_interval:
                return "web_edge_search_pacing"
            self._busy = True
            self._last_started = now
            return None

    def release(self, stop=None):
        with self._lock:
            self._busy = False
            if stop in _STOP_REASONS:
                self._cooldown_until = self.clock() + self.cooldown


_GATE = EdgeSearchGate()


async def _launch_context(playwright, profile_dir):
    """Persistent headless context on the dedicated profile.

    Edge (channel="msedge") on Windows, where it is part of the OS;
    bundled Chromium elsewhere, and as a fallback if Edge cannot
    start.  A profile already open in a visible Edge window (for
    example ``pc.present_search``) cannot be shared: that surfaces
    as ``web_edge_profile_busy`` and the caller falls back.
    """
    allowed = {"PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR",
               "TEMP", "TMP", "TMPDIR", "LANG", "LOCALAPPDATA",
               "APPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"}
    kwargs = dict(
        headless=True,
        chromium_sandbox=True,
        accept_downloads=False,
        service_workers="block",
        permissions=[],
        locale="ja-JP",
        viewport={"width": 1280, "height": 900},
        env={key: value for key, value in os.environ.items()
             if key.upper() in allowed},
        args=["--no-first-run"])
    channels = ["msedge", None] if os.name == "nt" else [None]
    last_error = None
    for channel in channels:
        try:
            return await playwright.chromium.launch_persistent_context(
                str(profile_dir), channel=channel, **kwargs)
        except Exception as error:  # playwright errors are not typed here
            last_error = error
            text = str(error).lower()
            if "already in use" in text or "processsingleton" in text \
                    or "singletonlock" in text \
                    or "user data directory is already" in text:
                raise WebStopped("web_edge_profile_busy") from error
    raise ValueError("web_edge_start_failed") from last_error


async def _read_candidate(page, url, fallback_title, permitted, on_failure):
    check(permitted)
    response = await page.goto(url, wait_until="domcontentloaded",
                               timeout=10000)
    check(permitted)
    status = response.status if response is not None else 0
    host = urlsplit(url).hostname
    if status == 429:
        raise WebStopped("web_edge_rate_limited")
    if status in (401, 403):
        if on_failure is not None:
            on_failure(host, "web_access_restricted")
        return None
    final = public_url(page.url)
    if final is None:
        if on_failure is not None:
            on_failure(host, "web_url_refused")
        return None
    try:
        await page.wait_for_load_state("networkidle", timeout=2500)
    except Exception:
        pass  # a page that keeps a connection open is still readable
    check(permitted)
    markup = await page.content()
    reason = stop_reason(page.url, markup, has_results=True)
    if reason is not None:
        if on_failure is not None:
            on_failure(urlsplit(final).hostname, reason)
        if reason == "web_search_challenge":
            raise WebStopped(reason)
        return None
    title, excerpt = await page.evaluate("""() => {
        const root = document.querySelector('main, article, [role=main]')
            || document.body;
        const clone = root.cloneNode(true);
        for (const el of clone.querySelectorAll(
            'script,style,template,iframe,noscript,nav,footer,form,aside,svg,object,embed,[hidden],[aria-hidden=true]'
        )) el.remove();
        return [document.title.slice(0, 250),
                (clone.innerText || '').slice(0, 9200)];
    }""")
    check(permitted)
    title = " ".join(str(title or "").split())[:250] or fallback_title
    excerpt = " ".join(str(excerpt or "").split())[:4600]
    if title and len(excerpt) >= 80:
        return (final, title, excerpt)
    if on_failure is not None:
        on_failure(urlsplit(final).hostname, "web_page_too_short")
    return None


async def search(query, permitted, *, profile_dir, on_failure=None,
                 gate=None, context_factory=None, budget_seconds=20.0):
    """Bing via dedicated Edge; [(url, title, excerpt)] from page bodies.

    Raises WebStopped when Bing or a candidate stops the route
    (human check, 429, login on the search page itself); raises a
    plain ValueError pacing code when the frequency cap refuses, so
    the caller still tries its guarded fallback for this variant.
    ``context_factory`` is the test seam: an async callable taking
    the profile dir and returning a Playwright-like context.
    """
    url = bing_search_url(query)  # validate before touching the gate
    gate = gate or _GATE
    pacing = gate.acquire()
    if pacing is not None:
        # Raised, not reported here: discover() records the step's
        # failure reason through on_failure, like every other step.
        raise ValueError(pacing)
    stop = None
    driver = None
    context = None
    # The caller's whole lookup budget is finite; this route must
    # leave time for the guarded fallback instead of eating it all
    # on slow candidate pages.
    deadline = time.monotonic() + budget_seconds
    try:
        check(permitted)
        if context_factory is not None:
            context = await context_factory(profile_dir)
        else:
            try:
                from playwright.async_api import async_playwright
            except ImportError as error:
                raise ValueError(
                    "web_browser_dependency_missing") from error
            driver = await async_playwright().start()
            context = await _launch_context(driver, profile_dir)

        async def guard(route):
            if _request_allowed(route.request.url):
                await route.continue_()
            else:
                await route.abort()

        await context.route("**/*", guard)
        if hasattr(context, "route_web_socket"):
            # HTTP routing does not cover WebSockets; a candidate
            # page must not open one to a local/private host either.
            async def guard_socket(ws_route):
                if _request_allowed(ws_route.url.replace("ws", "http", 1)):
                    ws_route.connect_to_server()
                else:
                    await ws_route.close()

            await context.route_web_socket("**/*", guard_socket)
        page = context.pages[0] if getattr(context, "pages", None) \
            else await context.new_page()
        check(permitted)
        response = await page.goto(url, wait_until="domcontentloaded",
                                   timeout=15000)
        check(permitted)
        status = response.status if response is not None else 0
        if status == 429:
            raise WebStopped("web_edge_rate_limited")
        if status in (401, 403):
            raise WebStopped("web_access_restricted")
        try:
            await page.wait_for_selector("li.b_algo", timeout=5000)
        except Exception:
            pass  # no results (or a stop page): judged from the markup
        check(permitted)
        markup = await page.content()
        links = bing_result_links(markup)
        reason = stop_reason(page.url, markup, has_results=bool(links))
        if reason is not None:
            raise WebStopped(reason)
        if not links:
            if on_failure is not None:
                on_failure(BING_HOST, "web_edge_no_results")
            return []
        # Distinct hosts in search order, read one at a time like a
        # person opening tabs; a failed host does not consume a slot.
        candidates = []
        seen_hosts = {BING_HOST}
        for target, title in links:
            host = urlsplit(target).hostname
            if host in seen_hosts:
                continue
            seen_hosts.add(host)
            candidates.append((target, title))
        results = []
        for target, title in candidates[:MAX_CANDIDATES_TRIED]:
            if len(results) >= MAX_RESULTS \
                    or time.monotonic() > deadline:
                break
            check(permitted)
            try:
                row = await _read_candidate(
                    page, target, title, permitted, on_failure)
            except PermissionError:
                raise
            except WebStopped:
                raise
            except Exception as error:  # navigation/render failure
                if on_failure is not None:
                    on_failure(urlsplit(target).hostname,
                               failure_reason(error)
                               if isinstance(error, ValueError)
                               else "web_browser_render_failed")
                continue
            if row:
                results.append(row)
        return results
    except WebStopped as error:
        stop = str(error)
        raise
    except (PermissionError, ValueError):
        raise
    except Exception as error:
        # Playwright timeouts and navigation errors are not typed as
        # ValueError/OSError; unconverted they escaped discover()'s
        # fallback entirely and the reply carried no Edge reason at
        # all.  Name the stop so the caller falls back and can say
        # why the broad route did not answer.
        code = "web_edge_timeout" \
            if "timeout" in type(error).__name__.lower() \
            else "web_edge_search_failed"
        raise ValueError(code) from error
    finally:
        try:
            if context is not None:
                await context.close()
        except Exception:
            pass
        try:
            if driver is not None:
                await driver.stop()
        except Exception:
            pass
        gate.release(stop)
