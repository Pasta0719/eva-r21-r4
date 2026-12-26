"""Read-only Web discovery using a dedicated offline renderer.

Only the guarded HTTPS client has network access. Chromium parses the static
documents in a fresh, offline context; page code never runs.

The default search chain is DuckDuckGo's HTML frontend (a general
index whose robots.txt permits the search path; measured on
2026-12-24 it answered a bot-check page instead of results both from
the measurement network and, the same day, from the owner's home
line, so it currently contributes its failure reason and nothing
else), then the Japanese Wikipedia API (an official
programmatic interface; encyclopedia coverage, strong on facts and
places, weak on
products and procedures), then Wiby (a small personal-site index that
returns nothing for ordinary Japanese queries, kept only as a last
resort).  Bing, Yahoo! JAPAN, Brave and Mojeek were measured on
2026-12-24: all four return rich Japanese results, but their robots.txt
disallows automated reading of the search path, so this guarded
client does not fetch them.  Public SearXNG instances mostly
answered 429 to automated queries, so they are not a default either;
an owner-named SearXNG or Wiby frontend is still honoured as the
single frontend, exactly as configured.

Conversation lookup additionally passes the dedicated Edge profile
directory: then the main route is Brave, Mojeek, then Bing read in
that real browser profile (``edge_search``; Bing returned unrelated
results to the automated browser on 2026-12-25 while answering a
person normally, so it is tried last of the three), which
deliberately relaxes the robots.txt / reader-user-agent /
DNS-pinning conditions above -- see that module's docstring for
exactly what is and is not relaxed -- and this guarded chain's
Wikipedia/Wiby steps become the fallback when every engine is
stopped, paced, or finds nothing readable.  Callers that do
not pass a profile (the autonomous public lane, whose query rate is
higher and which has no owner waiting on the answer) keep the
guarded chain exactly as before.
"""
from __future__ import annotations

import asyncio
import ipaddress
import html
from html.parser import HTMLParser
import json
import os
import re
import socket
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

NAME = "Web"
WIBY = "https://wiby.me/"
DUCKDUCKGO = "https://html.duckduckgo.com/html/"
WIKIPEDIA_JA_API = "https://ja.wikipedia.org/w/api.php"
# The chain tried, in order, when the configured frontend is the
# default.  "wikipedia-ja" is an API step, not an HTML frontend.
DEFAULT_SEARCH_CHAIN = (DUCKDUCKGO, "wikipedia-ja", WIBY)
AGENT = "EVA-Public-Reader"
MAX_BYTES = 750_000
DENIED_SUFFIXES = (".localhost", ".local", ".internal", ".test", ".onion", ".arpa",
                   ".invalid", ".example", ".alt", ".lan", ".home")
CSP = ("default-src 'none'; script-src 'none'; form-action 'none'; base-uri 'none'; "
       "frame-src 'none'; object-src 'none'; connect-src 'none'")

class _SameHostRedirect(Exception):
    def __init__(self, target):
        self.target = target


class WebStopped(ValueError):
    """Do not retry an access restriction within this permission epoch."""


def public_url(value):
    if (not isinstance(value, str) or not 1 <= len(value) <= 2048
            or not value.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in value)
            or "\\" in value):
        return None
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        if (parsed.scheme != "https" or parsed.netloc.lower() != host or not host
                or len(host) > 253 or host.endswith(DENIED_SUFFIXES)):
            return None
    except ValueError:
        return None
    labels = host.split(".")
    if (len(labels) < 2 or not labels[-1].isalpha()
            or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)):
        return None
    return urlunsplit(("https", host, parsed.path or "/", parsed.query, ""))


def search_url(frontend, query):
    base = public_url(frontend)
    if not isinstance(query, str) or not query.isprintable() or not 1 <= len(query) <= 90:
        raise ValueError("web_search_frontend_or_query_invalid")
    if base == WIBY:
        return base + "?" + urlencode({"q": query})
    if base == DUCKDUCKGO:
        # kl=jp-jp asks for Japanese-region results; without it a
        # Japanese query still works but ranks global pages first.
        return base + "?" + urlencode({"q": query, "kl": "jp-jp"})
    if (not base or urlsplit(base).path != "/search" or urlsplit(base).query
            or urlsplit(base).hostname in {"wiby.me", "html.duckduckgo.com",
                                           "duckduckgo.com"}):
        raise ValueError("web_search_frontend_or_query_invalid")
    return base + "?" + urlencode({"q": query, "categories": "general"})


def public_ip(value):
    ip = ipaddress.ip_address(value)
    # IPv4-in-IPv6, translation and transition addresses fail closed.
    if isinstance(ip, ipaddress.IPv6Address) and (
            ip.ipv4_mapped is not None or ip.sixtofour is not None or ip.teredo is not None
            or ip in ipaddress.ip_network("64:ff9b::/96")):
        return False
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_link_local)


def check(permitted):
    if not permitted():
        raise PermissionError("public_research_revoked")


class Reader:
    def __init__(self, permitted):
        self.permitted = permitted
        self.http = httpx.AsyncClient(trust_env=False, follow_redirects=False,
            timeout=httpx.Timeout(6), limits=httpx.Limits(max_keepalive_connections=0),
            headers={"User-Agent": AGENT + "/1.0", "Accept-Encoding": "identity"})

    async def get(self, url, media, *, absent_ok=False, headers=None,
                  _redirects=0):
        canonical = public_url(url)
        if canonical != url:
            raise ValueError("web_url_refused")
        host = urlsplit(url).hostname
        check(self.permitted)
        addresses = await asyncio.get_running_loop().getaddrinfo(
            host + ".", 443, type=socket.SOCK_STREAM)
        ips = list(dict.fromkeys(row[4][0] for row in addresses))
        if not ips or not all(public_ip(ip) for ip in ips):
            raise ValueError("web_dns_refused")
        # Connect to the checked address, with original DNS name for TLS
        # verification and HTTP Host; the client never re-resolves it.
        ip = next((ip for ip in ips if ":" not in ip), ips[0])
        if ":" in ip:
            ip = "[" + ip + "]"
        pinned = httpx.URL(url).copy_with(host=ip.strip("[]"))
        check(self.permitted)
        try:
            return await self._get_once(url, host, pinned, media, absent_ok,
                                        _redirects, headers)
        except _SameHostRedirect as redirect:
            # The stream is closed here; re-validate the target through
            # the full public-URL/DNS pinning path.
            return await self.get(redirect.target, media,
                                  absent_ok=absent_ok, headers=headers,
                                  _redirects=_redirects + 1)

    async def _get_once(self, url, host, pinned, media, absent_ok, _redirects,
                        headers=None):
        async with self.http.stream("GET", pinned,
                headers={"Host": host, **(headers or {})},
                extensions={"sni_hostname": host}) as response:
            check(self.permitted)
            status = response.status_code
            if 300 <= status < 400:
                # Follow redirects to another public HTTPS host too
                # (www -> apex, publisher -> CDN are how official
                # pages and feeds actually answer), re-validating
                # every hop through the full public-URL/DNS pinning
                # path.  Private, credentialed, ported or plain-HTTP
                # targets stay refused by public_url, and the hop
                # count is bounded so a redirect loop ends named.
                location = response.headers.get("location", "")
                target = public_url(urljoin(url, location)) if location else None
                if target is None or _redirects >= 5:
                    raise ValueError("web_redirect_not_followed")
                # The redirect body is never read: reading it would
                # pull an unbounded response just to discard it.  The
                # stream context closes it unread.
                raise _SameHostRedirect(target)
            if status in (401, 403, 407, 451):
                raise WebStopped("web_access_restricted")
            if status == 429:
                raise WebStopped("web_rate_limited")
            if absent_ok and status in (404, 410):
                return None
            if status in (404, 410):
                raise ValueError("web_page_not_found")
            if status >= 500:
                raise ValueError("web_site_error")
            if status >= 400:
                raise ValueError("web_http_error")
            content_type = response.headers.get("content-type", "")
            declared = content_type.partition(";")[0].lower().strip()
            # Some official servers omit Content-Type entirely or
            # label everything octet-stream; the bytes are decoded
            # and judged below either way, so a missing/generic
            # label must not refuse a readable page.  A declared
            # different type (PDF, image) still refuses.
            if declared and declared != "application/octet-stream" \
                    and declared not in media:
                if declared == "application/pdf":
                    raise ValueError("web_pdf_unreadable")
                raise ValueError("web_media_refused")
            # We ask for identity encoding, but some publishers gzip
            # anyway; refusing those pages turned readable feeds and
            # documents into silent failures.  aiter_bytes decodes
            # the declared encoding and the cap below bounds the
            # decoded size, so a compression bomb still stops here.
            buf = bytearray()
            async for block in response.aiter_bytes(16384):
                check(self.permitted)
                buf.extend(block)
                if len(buf) > MAX_BYTES:
                    if media & {"text/html", "application/xhtml+xml"}:
                        # A large official page is truncated to its
                        # readable head instead of refused whole:
                        # the answer (hours, dates) is usually in
                        # the part already received, and the cap
                        # still bounds memory.
                        del buf[MAX_BYTES:]
                        break
                    raise ValueError("web_document_limit")
            if buf.startswith((b"\xff\xfe", b"\xfe\xff")):
                return bytes(buf).decode("utf-16", errors="replace")
            if buf.startswith(b"\xef\xbb\xbf"):
                return bytes(buf).decode("utf-8-sig", errors="replace")
            charset = re.search(r"charset\s*=\s*[\x22']?([a-zA-Z0-9_-]+)", content_type, re.I)
            if charset is None:
                # Municipal pages often declare Shift_JIS only in a
                # meta tag, sometimes after a long head full of
                # scripts; decoding those as UTF-8 turned readable
                # Japanese into mojibake that no relevance check
                # could match.
                meta = re.search(
                    rb"<meta[^>]+charset\s*=\s*[\x22']?([a-zA-Z0-9_-]+)",
                    bytes(buf[:16384]), re.I)
                charset = meta
            encoding = (charset.group(1).decode("ascii", "replace")
                        if charset and isinstance(charset.group(1), bytes)
                        else charset.group(1) if charset
                        else "utf-8").lower()
            # The spellings Japanese servers actually use.
            encoding = {"shift-jis": "shift_jis", "sjis": "shift_jis",
                        "x-sjis": "shift_jis", "windows-31j": "shift_jis",
                        "cp932": "shift_jis", "ms932": "shift_jis",
                        "eucjp": "euc-jp", "x-euc-jp": "euc-jp",
                        "iso2022jp": "iso-2022-jp",
                        "utf8": "utf-8"}.get(encoding, encoding)
            if encoding not in {"utf-8", "iso-8859-1", "windows-1252", "shift_jis", "euc-jp", "iso-2022-jp"}:
                # An unknown label with UTF-8 bytes is still
                # readable; only refuse when UTF-8 also fails.
                try:
                    return bytes(buf).decode("utf-8")
                except UnicodeDecodeError:
                    raise ValueError("web_charset_unsupported")
            return buf.decode(encoding, errors="replace")

    async def _robots_gate(self, url, *, max_pacing_wait=5, on_pacing=None):
        robots_url = "https://" + urlsplit(url).hostname + "/robots.txt"
        try:
            rules = await self.get(
                robots_url, {"text/plain", "text/html"}, absent_ok=True)
        except ValueError as error:
            # A robots.txt that itself is refused (403, a redirect
            # we cannot follow, a non-text error page) carries no
            # rules: RFC 9309 treats a 4xx robots as unrestricted.
            # It must not veto a page the site otherwise serves.
            # Rate limiting and server errors still stop us.
            if str(error) not in {"web_access_restricted",
                                  "web_redirect_not_followed",
                                  "web_media_refused",
                                  "web_http_error",
                                  "web_page_not_found"}:
                raise
            rules = None
        if rules is not None and "<html" in rules[:512].lower():
            rules = None  # an HTML error page is not a robots file
        if rules is not None:
            robots = RobotFileParser()
            robots.parse(rules.splitlines())
            if not robots.can_fetch(AGENT, url):
                raise WebStopped("web_robots_disallowed")
            if max_pacing_wait:
                # A one-shot reader is conservative: honor the largest declared
                # delay (including any other agent group), and wait the entire
                # rate window instead of making a burst of requests.
                delays = []
                for line in rules.splitlines():
                    name, _, value = line.split("#", 1)[0].partition(":")
                    name, value = name.strip().lower(), value.strip()
                    if name not in {"crawl-delay", "request-rate"}:
                        continue
                    pattern = (r"([0-9]{1,8})(?:\.([0-9]{1,6}))?" if name == "crawl-delay"
                               else r"([1-9][0-9]{0,7})\s*/\s*([1-9][0-9]{0,7})")
                    match = re.fullmatch(pattern, value)
                    if not match:
                        raise WebStopped("web_robots_pacing_unsupported")
                    delay = (int(match[2]) if name == "request-rate"
                             else int(match[1]) + bool(match[2] and int(match[2])))
                    delays.append(delay)
                delay = max(delays, default=0)
                if delay > max_pacing_wait:
                    raise WebStopped("web_robots_pacing_over_budget")
                if delay:
                    if on_pacing is not None:
                        on_pacing(delay)
                    await asyncio.sleep(delay)
                    check(self.permitted)
            elif robots.crawl_delay(AGENT) or robots.request_rate(AGENT):
                raise WebStopped("web_robots_pacing")

    async def feed(self, url, *, max_pacing_wait=5, on_pacing=None):
        """An RSS/Atom feed, under the same guards as a document."""
        await self._robots_gate(url, max_pacing_wait=max_pacing_wait,
                                on_pacing=on_pacing)
        return await self.get(url, {"application/rss+xml",
                                    "application/atom+xml",
                                    "application/xml", "text/xml"})

    async def api(self, url, *, max_pacing_wait=5, on_pacing=None):
        """A public JSON API, under the same guards as a document."""
        await self._robots_gate(url, max_pacing_wait=max_pacing_wait,
                                on_pacing=on_pacing)
        return await self.get(url, {"application/json"})

    async def document(self, url, *, max_pacing_wait=5, on_pacing=None):
        await self._robots_gate(url, max_pacing_wait=max_pacing_wait,
                                on_pacing=on_pacing)
        body = await self.get(url, {"text/html", "application/xhtml+xml"})
        if re.search(r"captcha|challenge-form", body[:20_000], re.I) and not re.search(
                r'class=["\x27][^"\x27]*\bresult\b', body[:40_000], re.I):
            if re.search(r"<(?:form|iframe)\b[^>]*(?:captcha|challenge)|verify (?:that )?you are human",
                         body[:20_000], re.I):
                raise WebStopped("web_challenge")
        return body


class InertDocument(HTMLParser):
    # Strip active and resource-bearing markup *before* Chromium sees it.
    # Footer/aside are NOT dropped: opening hours, addresses and
    # phone numbers on municipal and facility pages very often live
    # exactly there, and dropping them removed the answer while
    # keeping the page.  Navigation and forms stay dropped.
    DROP = {"script", "style", "template", "iframe", "noscript", "nav",
            "form", "svg", "object", "embed", "button", "select",
            "textarea"}
    SAFE = {"title", "main", "article", "section", "div", "span", "h1", "h2", "h3",
            "h4", "h5", "h6", "p", "a", "ul", "ol", "li", "pre", "blockquote",
            "table", "caption", "tr", "td", "th", "dl", "dt", "dd",
            "header", "footer", "aside", "address", "time", "small",
            "strong", "em", "b", "i", "br", "hr"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.hidden = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self.hidden or tag in self.DROP or "hidden" in attrs or attrs.get("aria-hidden") == "true":
            if tag not in self.VOID:
                if len(self.hidden) >= 256:
                    raise ValueError("web_document_nesting")
                self.hidden.append(tag)
            return
        if tag in self.SAFE:
            clean = []
            if tag == "article" and "result" in (attrs.get("class") or "").split():
                clean.append('class="result"')
            if tag == "a" and (url := public_url(attrs.get("href"))):
                if "tlink" in (attrs.get("class") or "").split():
                    clean.append('class="tlink"')
                clean.append('href="' + html.escape(url, quote=True) + '"')
            if attrs.get("role") == "main":
                clean.append('role="main"')
            self.out.append("<" + " ".join([tag, *clean]) + ">")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
        elif tag in self.SAFE and tag not in self.VOID:
            self.out.append("</" + tag + ">")

    def handle_data(self, data):
        if not self.hidden:
            self.out.append(html.escape(data))

    @classmethod
    def render(cls, markup):
        parser = cls()
        parser.feed(markup)
        parser.close()
        return "".join(parser.out)


class Browser:
    async def __aenter__(self):
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise ValueError("web_browser_dependency_missing") from exc
        self.driver = await async_playwright().start()
        try:
            allowed = {"PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG"}
            self.browser = await self.driver.chromium.launch(headless=True, chromium_sandbox=True,
                channel="msedge" if os.name == "nt" else None,
                env={key: value for key, value in os.environ.items() if key.upper() in allowed},
                args=["--disable-background-networking", "--disable-quic",
                      "--proxy-server=http://127.0.0.1:1", "--proxy-bypass-list=<-loopback>",
                      "--host-resolver-rules=MAP * ~NOTFOUND"])
        except BaseException as exc:
            await self.driver.stop()
            if exc.__class__.__module__.startswith("playwright."):
                raise ValueError("web_browser_start_failed") from exc
            raise
        return self

    async def __aexit__(self, *exc):
        try:
            await self.browser.close()
        finally:
            await self.driver.stop()

    async def read(self, markup, *, searching):
        context = await self.browser.new_context(offline=True, java_script_enabled=False,
            service_workers="block", accept_downloads=False, permissions=[])
        try:
            await context.route("**/*", lambda route: route.abort())
            page = await context.new_page()
            await page.set_content('<meta http-equiv="Content-Security-Policy" content="' + CSP + '">' + InertDocument.render(markup),
                                   wait_until="domcontentloaded", timeout=5000)
            if page.url != "about:blank":
                raise ValueError("web_browser_navigation_refused")
            if searching:
                # Organic result links only; no buttons, forms or pagination.
                selector = "a.tlink[href]" if searching == "wiby" else "article.result h3 a[href]"
                return await page.locator(selector).evaluate_all(
                    "nodes => nodes.slice(0, 12).map(a => a.getAttribute('href').slice(0, 2049))")
            result = await page.evaluate("""() => {
                const roots = [...document.querySelectorAll(
                    'main, article, [role=main]')];
                if (document.body) roots.push(document.body);
                let best = '';
                for (const root of roots) {
                    const clone = root.cloneNode(true);
                    for (const el of clone.querySelectorAll(
                        'script,style,template,iframe,noscript,nav,form,svg,object,embed,button,select,textarea,[hidden],[aria-hidden=true]'
                    )) el.remove();
                    const text = (clone.innerText
                        || clone.textContent || '').slice(0, 9200);
                    if (text.length > best.length) best = text;
                }
                return [document.title.slice(0,250), best.slice(0,9200)];
            }""")
            return result
        except Exception as exc:
            if exc.__class__.__module__.startswith("playwright."):
                if "timeout" in type(exc).__name__.lower() \
                        or "timeout" in str(exc).lower():
                    raise ValueError("web_candidate_timeout") from exc
                raise ValueError("web_browser_render_failed") from exc
            raise
        finally:
            await context.close()


def failure_reason(error):
    """A stable reason code for a failed candidate fetch.

    The code travels to the caller's record instead of being discarded,
    so an excluded host (robots pacing, cross-host redirect, access
    restriction) stays visible in diagnostics and user-facing replies.
    """
    text = str(error)
    if isinstance(error, ValueError) and re.fullmatch(r"[a-z][a-z0-9_]{2,63}", text):
        return text
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status in (404, 410):
            return "web_page_not_found"
        if status == 429:
            return "web_rate_limited"
        if status in (401, 403, 407, 451):
            return "web_access_restricted"
        if status >= 500:
            return "web_site_error"
        return "web_http_error"
    name = type(error).__name__
    return {
        "ConnectTimeout": "web_candidate_timeout",
        "ReadTimeout": "web_candidate_timeout",
        "PoolTimeout": "web_candidate_timeout",
        "TimeoutException": "web_candidate_timeout",
        "ConnectError": "web_candidate_connection_failed",
        "ReadError": "web_candidate_connection_failed",
        "WriteError": "web_candidate_connection_failed",
        "RemoteProtocolError": "web_candidate_connection_failed",
        "NetworkError": "web_candidate_connection_failed",
        "DecodingError": "web_encoding_refused",
        "TooManyRedirects": "web_redirect_not_followed",
        "InvalidURL": "web_url_refused",
        "gaierror": "web_candidate_dns_failed",
    }.get(name, name)


def duckduckgo_result_links(markup):
    """Result URLs from a DuckDuckGo HTML results page.

    Organic results are anchors with class result__a whose href is a
    duckduckgo.com/l/?uddg=<encoded target> redirect.  The target is
    unwrapped here, in plain parsing, so the redirect host itself is
    never fetched and only public HTTPS targets survive.  An anomaly
    (bot-check) page carries no results; it is reported as a challenge
    instead of looking like an empty index.
    """
    links = []
    for match in re.finditer(
            r"""<a\b[^>]*\bclass=["'][^"']*\bresult__a\b[^"']*["'][^>]*\bhref=["']([^"']+)["']"""
            r"""|<a\b[^>]*\bhref=["']([^"']+)["'][^>]*\bclass=["'][^"']*\bresult__a\b[^"']*["']""",
            markup):
        href = html.unescape(match.group(1) or match.group(2))
        parsed = urlsplit(urljoin("https://duckduckgo.com/", href))
        if parsed.hostname in {"duckduckgo.com", "html.duckduckgo.com"}:
            targets = parse_qs(parsed.query).get("uddg") or []
            href = unquote(targets[0]) if targets else ""
        if target := public_url(href):
            links.append(target)
    if not links and re.search(
            r"anomaly|challenge|verify (?:that )?you are human|captcha",
            markup, re.I):
        raise WebStopped("web_search_challenge")
    return links


def _wiki_contact():
    contact = os.environ.get("EVA_WIKIMEDIA_CONTACT", "").strip()
    if not (contact and contact.isascii() and contact.isprintable()
            and len(contact) <= 200 and not set(contact) & set('()<>"')):
        contact = "https://github.com/Pasta0719/eva-r21-r4"
    return f"EVA-Local/1.2 ({contact}; read-only public research)"


async def _wikipedia_ja_pages(reader, query, permitted, on_failure):
    """Japanese Wikipedia search extracts through the official API.

    This is the chain's encyclopedia step: it needs no browser, so it
    still answers when the renderer is unavailable, and its coverage
    (facts, places, named things) complements a general index.  It is
    not a substitute for one: product specifications, opening hours
    and official procedures are usually absent or stale here.
    """
    url = WIKIPEDIA_JA_API + "?" + urlencode({
        "action": "query", "format": "json", "formatversion": "2",
        "prop": "extracts", "exintro": "1", "explaintext": "1",
        "exlimit": "5", "generator": "search", "gsrnamespace": "0",
        "gsrsearch": query, "gsrlimit": "5", "maxlag": "5"})
    agent = _wiki_contact()
    body = await reader.get(url, {"application/json"},
                            headers={"User-Agent": agent,
                                     "Api-User-Agent": agent})
    check(permitted)
    try:
        data = json.loads(body)
    except (TypeError, ValueError) as error:
        raise ValueError("web_search_invalid_response") from error
    if not isinstance(data, dict) or "error" in data:
        raise ValueError("web_search_invalid_response")
    pages = (data.get("query") or {}).get("pages") or []
    pages = sorted((page for page in pages if isinstance(page, dict)),
                   key=lambda page: page.get("index") or 99)
    results = []
    for page in pages[:5]:
        page_id = page.get("pageid")
        title = " ".join(str(page.get("title") or "").split())[:250]
        excerpt = " ".join(str(page.get("extract") or "").split())[:4600]
        target = public_url(f"https://ja.wikipedia.org/?curid={page_id}") \
            if isinstance(page_id, int) and page_id > 0 else None
        # A short intro (a small facility, a new term) is still
        # material; relevance is judged by the caller.
        if target and title and len(excerpt) >= 40:
            results.append((target, title, excerpt))
    if not results and on_failure is not None:
        on_failure("ja.wikipedia.org", "web_search_no_results")
    return results[:4]


async def _discover_frontend(frontend, query, permitted, reader,
                             browser_factory, on_failure):
    url = search_url(frontend, query)
    async with browser_factory() as browser:
        check(permitted)
        markup = await reader.document(url)
        check(permitted)
        if public_url(frontend) == DUCKDUCKGO:
            # Parsed here, not in the renderer: result hrefs are
            # redirect wrappers the inert-document filter would drop.
            links = duckduckgo_result_links(markup)
        else:
            links = await browser.read(
                markup,
                searching="wiby" if public_url(frontend) == WIBY else True)
        # Distinct hosts, in search order.  A failed host does not
        # consume a result slot: fetching continues down the list
        # until enough pages are read or candidates run out, with
        # a small concurrency bound instead of strict serial waits.
        # First result per host first, then same-host extras: if
        # the official site's first page will not read, its other
        # page is still a candidate instead of being discarded.
        candidates = []
        extras = []
        seen_hosts = {urlsplit(url).hostname}
        seen_targets = set()
        for value in links[:12]:
            target = public_url(value)
            if not target or target in seen_targets:
                # The same page listed twice (a search result and a
                # sitelink, say) must be fetched once: the second
                # fetch returns the same text and burns a result
                # slot that another page could have filled.  A
                # different page on the same host stays an extra.
                continue
            seen_targets.add(target)
            host = urlsplit(target).hostname
            if host in seen_hosts:
                extras.append(target)
            else:
                seen_hosts.add(host)
                candidates.append(target)
        candidates += extras
        if not candidates and on_failure is not None:
            # An empty result list is a reason, not silence: the
            # caller must be able to say the search found nothing
            # instead of ending in a bare failure sentence.
            on_failure(urlsplit(url).hostname, "web_search_no_results")
        semaphore = asyncio.Semaphore(3)

        async def fetch(target):
            async with semaphore:
                check(permitted)
                try:
                    body = await reader.document(target)
                    check(permitted)
                    title, excerpt = await browser.read(body, searching=False)
                except PermissionError:
                    raise
                except (httpx.HTTPError, ValueError, OSError) as error:
                    if on_failure is not None:
                        on_failure(urlsplit(target).hostname,
                                   failure_reason(error))
                    return None
                check(permitted)
                # A page with no <title> but a readable body is
                # still a source; name it by its host instead of
                # discarding it.  The excerpt cap matches the
                # renderer's, so passage selection in the caller
                # can reach past a long header/navigation block.
                title = " ".join(str(title or "").split())[:250] \
                    or urlsplit(target).hostname or target
                excerpt = " ".join(str(excerpt or "").split())[:9200]
                if len(excerpt) >= 40:
                    return (target, title, excerpt)
                if on_failure is not None:
                    on_failure(urlsplit(target).hostname,
                               "web_page_too_short")
                return None

        results = []
        for start in range(0, len(candidates), 4):
            batch = candidates[start:start + 4]
            fetched = await asyncio.gather(*(fetch(t) for t in batch))
            results.extend(row for row in fetched if row)
            # Four readable pages are enough only once one carries
            # the asked-for attribute; otherwise a person opens
            # the next candidates instead of stopping at pages
            # that never answer the question.
            if len(results) >= 4 and _attribute_satisfied(
                    results, query):
                break
        return _merge_pages(results, [], query, cap=4)


# Attribute/generic words name what is asked about a topic, not the
# topic itself: a page mentioning only 開館時間 (or its English
# equivalent, which does not even contain the word) is not about
# 練馬区 図書館.  They never make a page relevant on their own when
# the query also names a distinctive term.
_GENERIC_QUERY_WORDS = {
    "開館時間", "営業時間", "公式", "最新", "ニュース", "見出し",
    "情報", "料金", "入場料", "場所", "住所", "時刻表", "運行状況",
    "開催日", "発売日", "公開日", "バージョン", "latest", "version",
    "高さ", "重さ", "大きさ", "人口", "面積", "標高", "値段", "価格",
    "意味", "読み方", "作り方", "使い方", "違い", "理由", "方法",
    "手順", "条件", "期間", "日程",
}


# Operational attributes (hours, fees, timetables, address) live on
# the operator's own page.  A relevant page without the attribute --
# an encyclopedia article about a company, asked for its opening
# hours -- is material, not an answer, and must not end the chain
# while another step could still reach the operator page.
_OPERATIONAL_QUERY_WORDS = {
    "開館時間", "営業時間", "料金", "入場料", "時刻表", "運行状況",
    "開催日", "発売日", "公開日", "場所", "住所",
}
_HOURS_QUERY_WORDS = {"開館時間", "営業時間"}
_TIME_VALUE = re.compile(r"\d{1,2}\s*(?:時|:|：)\s*\d{0,2}")
# Video pages are not where opening hours live, and their text is
# full of playback positions (0:00, 4:23, 40:45) that look exactly
# like clock times.  On 2026-12-25 a facility-hours lookup read a
# YouTube page whose title matched the facility name, and those
# positions counted as "a time is written here", ending the
# search before the operator page.  Hosts are the well-known
# video platforms; the path shapes catch a video page on any
# other site (an operator's own /video/ introduction included --
# for an hours question it is still a video, not the hours page).
_VIDEO_HOST = re.compile(
    r"(?:^|\.)(?:youtube\.com|youtube-nocookie\.com|youtu\.be|"
    r"nicovideo\.jp|vimeo\.com|dailymotion\.com|twitch\.tv|"
    r"tiktok\.com|bilibili\.com)$")
_VIDEO_PATH = re.compile(
    r"/(?:watch|shorts|reel|reels|video|videos)(?:[/_.-]|$)", re.I)
# Hours actually stated, as opposed to a playback position: a
# Japanese 時 expression, or a colon-clock range.  A lone colon
# value (4:23) is how a chapter list writes a position, so on a
# video page it never counts by itself.
_STATED_HOURS = re.compile(
    r"(?<!\d)(?:午前|午後)?\s*(?:[01]?\d|2[0-3])\s*時(?!間)"
    r"(?:\s*[0-5]\d\s*分?|\s*半)?"
    r"|(?<!\d)(?:[01]?\d|2[0-3])[:：][0-5]\d\s*"
    r"(?:～|~|-|–|—|から|まで)\s*"
    r"(?:[01]?\d|2[0-3])[:：][0-5]\d")


def is_video_page(url):
    """Whether a candidate URL is a video page, by host or shape."""
    parsed = urlsplit(str(url or ""))
    host = (parsed.hostname or "").lower()
    return bool(_VIDEO_HOST.search(host)
                or _VIDEO_PATH.search(parsed.path or ""))


def _video_hours_stated(text, wanted):
    """Hours stated near the asked-for word on a video page.

    The word alone in a title (「○○図書館の開館時間について」)
    with only playback positions in the body is not an answer;
    the stated hours must sit near the word, in a shape a
    playback position does not take.
    """
    for word in wanted:
        start = 0
        while True:
            index = text.find(word, start)
            if index < 0:
                break
            window = text[max(0, index - 40):index + len(word) + 120]
            if _STATED_HOURS.search(window):
                return True
            start = index + len(word)
    return False


def attribute_satisfied(results, query):
    """Whether read pages carry the attribute the query asks for.

    Relevant is not answered: a page about the operator that
    carries no opening hours is material, not an answer, and
    must not end the search while another candidate could still
    reach the operator page.  Queries naming no operational
    attribute are satisfied by relevance alone.  This is the one
    shared judgement: the Edge route, the guarded chain and the
    conversation caller all ask here, so a shape fixed in one
    place (video playback positions counting as clock times,
    2026-12-25) is fixed everywhere.
    """
    wanted = [word for word in str(query).split()
              if word in _OPERATIONAL_QUERY_WORDS]
    if not wanted:
        return True
    hours = [word for word in wanted if word in _HOURS_QUERY_WORDS]
    for url, title, body in results:
        text = f"{title} {body}"
        row_wanted = wanted
        if hours and is_video_page(url):
            # Playback positions are not opening hours, and the
            # hours word in a video title is not either; only
            # hours stated as hours count, and the search keeps
            # going past the video until they are found.
            if _video_hours_stated(text, hours):
                return True
            row_wanted = [word for word in wanted
                          if word not in _HOURS_QUERY_WORDS]
            if not row_wanted:
                continue
        for word in row_wanted:
            if word in text:
                return True
            if word in {"開館時間", "営業時間", "時刻表"} \
                    and _TIME_VALUE.search(text):
                return True
    return False


_attribute_satisfied = attribute_satisfied


def _merge_pages(first, second, query, cap=6):
    """Distinct pages, attribute-carrying ones first."""
    seen = set()
    merged = []
    for row in [*first, *second]:
        if row[0] in seen:
            continue
        seen.add(row[0])
        merged.append(row)
    merged.sort(key=lambda row: not _attribute_satisfied([row], query))
    return merged[:cap]


def _mentions_query(results, query):
    """Readable pages that mention a distinctive query term.

    A coarse gate for the search chain, not the caller's relevance
    judgement: it only decides whether a step's pages are about the
    query at all.  On 2026-12-24 the library self-check's candidate
    failures were English quote sites (brainyquote, quoterism) and
    ``web_no_relevant_page``: a step had returned readable pages
    that never mention 練馬区 or 図書館, the chain stopped there
    because the pages were readable, and the Japanese Wikipedia
    step behind it never ran for that variant.  Obtained is not
    relevant, in the chain as much as in the caller.
    """
    distinctive = []
    for word in str(query).split():
        if re.fullmatch(r"\d+年\d+月\d+日", word):
            continue
        for part in word.split("の"):
            if len(part) >= 2 and part not in _GENERIC_QUERY_WORDS \
                    and part not in distinctive:
                distinctive.append(part)
    if not distinctive:
        # A broad headline/attribute-only query passes by
        # construction, as in the caller's relevance judgement.
        return results
    kept = []
    for url, title, body in results:
        haystack = re.sub(
            r"[\s\-・_]+", "",
            f"{title} {body} {url}".casefold())
        if any(re.sub(r"[\s\-・_]+", "", word.casefold()) in haystack
               for word in distinctive):
            kept.append((url, title, body))
    return kept


async def discover(frontend, query, permitted, *, reader_factory=Reader,
                   browser_factory=Browser, on_failure=None,
                   edge_profile_dir=None, edge_searcher=None,
                   edge_visible=False):
    """Search, returning [(url, title, excerpt)] from readable pages.

    With the default frontend the chain is DuckDuckGo HTML, then the
    Japanese Wikipedia API, then Wiby: one step failing or finding
    nothing readable moves to the next, and every step's failure
    reason is reported through on_failure instead of being discarded.
    When ``edge_profile_dir`` is given (conversation lookup, the
    startup self-check through it, and the learning/public lane,
    each with its own dedicated profile), Brave, Mojeek, then Bing
    in that profile are the main route instead of DuckDuckGo --
    which currently answers a bot check even from the owner's home
    line -- stopping at the first engine whose pages carry the
    asked-for attribute, and Wikipedia/Wiby stay as the fallback.
    ``edge_visible`` opens that window on screen and minimizes it
    immediately; every production caller asks for it since
    2026-12-27.
    see ``edge_search`` for the guard relaxation that involves.  An
    owner-named frontend (SearXNG, Wiby) is the single step, as
    configured, profile or not.  Permission revocation always stops
    the whole search.
    """
    search_url(frontend, query)  # validate before any fetching
    if public_url(frontend) != DUCKDUCKGO:
        chain = (frontend,)
    elif edge_profile_dir:
        chain = ("edge-brave", "edge-mojeek", "edge-bing",
                 "wikipedia-ja", WIBY)
    else:
        chain = DEFAULT_SEARCH_CHAIN
    reader = reader_factory(permitted)
    last_error = None
    # Relevant pages that do not carry the asked-for operational
    # attribute, kept as material while later steps look for the
    # page that does.  Returned only if no step does better.
    fallback_pages = []
    try:
        for index, step in enumerate(chain):
            check(permitted)
            try:
                if step.startswith("edge-"):
                    if edge_searcher is None:
                        from . import edge_search
                        edge_searcher = edge_search.search
                    # visible is passed only when asked, so the
                    # hidden route's call shape is unchanged.
                    results = await edge_searcher(
                        query, permitted,
                        profile_dir=edge_profile_dir,
                        on_failure=on_failure,
                        engine=step.removeprefix("edge-"),
                        **({"visible": True} if edge_visible else {}))
                elif step == "wikipedia-ja":
                    results = await _wikipedia_ja_pages(
                        reader, query, permitted, on_failure)
                else:
                    results = await _discover_frontend(
                        step, query, permitted, reader, browser_factory,
                        on_failure)
            except PermissionError:
                raise
            except (httpx.HTTPError, ValueError, OSError) as error:
                last_error = error
                if on_failure is not None:
                    host = {"wikipedia-ja": "ja.wikipedia.org",
                            "edge-brave": "search.brave.com",
                            "edge-mojeek": "www.mojeek.com",
                            "edge-bing": "www.bing.com"}.get(
                                step, urlsplit(step).hostname)
                    on_failure(host, failure_reason(error))
                continue
            check(permitted)
            if results:
                relevant = _mentions_query(results, query)
                if relevant:
                    if _attribute_satisfied(relevant, query):
                        return _merge_pages(relevant, fallback_pages,
                                            query)
                    if (step.startswith("edge-")
                            or step == "wikipedia-ja") \
                            and index + 1 < len(chain):
                        # The general index or the encyclopedia
                        # found pages about the topic but none
                        # carrying the hours/fees asked for: keep
                        # them as material and let the next step
                        # look for the operator page, instead of
                        # ending the chain on a page that cannot
                        # answer (くら寿司 営業時間 read only the
                        # encyclopedia company article, 2026-12-25).
                        fallback_pages = _merge_pages(
                            fallback_pages, relevant, query)
                        if on_failure is not None:
                            host = {"wikipedia-ja": "ja.wikipedia.org",
                                    "edge-brave": "search.brave.com",
                            "edge-mojeek": "www.mojeek.com",
                            "edge-bing": "www.bing.com"}.get(
                                        step, urlsplit(step).hostname)
                            on_failure(host, "web_no_attribute_page")
                        continue
                    return _merge_pages(relevant, fallback_pages, query)
                if index + 1 < len(chain):
                    # Readable but about something else (English
                    # quote sites for a Japanese facility question):
                    # this step found nothing for the query, so the
                    # next step still gets its turn instead of the
                    # chain ending on irrelevant pages.  The last
                    # step keeps the old contract and returns what
                    # it read; the caller judges relevance there.
                    if on_failure is not None:
                        host = {"wikipedia-ja": "ja.wikipedia.org",
                                "edge-brave": "search.brave.com",
                            "edge-mojeek": "www.mojeek.com",
                            "edge-bing": "www.bing.com"}.get(
                                    step, urlsplit(step).hostname)
                        on_failure(host, "web_no_relevant_page")
                    continue
                return _merge_pages(results, fallback_pages, query)
        if fallback_pages:
            return fallback_pages
        if last_error is not None and len(chain) == 1:
            # A single configured frontend keeps its old contract:
            # the caller sees the stop/failure itself (the public
            # lane parks the channel on WebStopped, for example).
            raise last_error
        if last_error is not None and isinstance(last_error, WebStopped):
            # Every step was stopped or empty; surfacing the stop
            # lets the public lane park instead of hammering, while
            # on_failure already carries each step's reason.
            raise last_error
        return []
    finally:
        await reader.http.aclose()
