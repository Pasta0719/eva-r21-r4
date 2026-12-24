"""Experimental, read-only Web discovery using a dedicated offline renderer.

Only the guarded HTTPS client has network access. Chromium parses the static
documents in a fresh, offline context; page code never runs. The search
frontend is an opt-in Wiby or authorized SearXNG HTML page, not a search API.
"""
from __future__ import annotations

import asyncio
import ipaddress
import html
from html.parser import HTMLParser
import os
import re
import socket
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

NAME = "Web"
WIBY = "https://wiby.me/"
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
    if (not base or urlsplit(base).path != "/search" or urlsplit(base).query
            or urlsplit(base).hostname == "wiby.me"):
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

    async def get(self, url, media, *, absent_ok=False, _redirects=0):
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
                                        _redirects)
        except _SameHostRedirect as redirect:
            # The stream is closed here; re-validate the target through
            # the full public-URL/DNS pinning path.
            return await self.get(redirect.target, media,
                                  absent_ok=absent_ok,
                                  _redirects=_redirects + 1)

    async def _get_once(self, url, host, pinned, media, absent_ok, _redirects):
        async with self.http.stream("GET", pinned, headers={"Host": host},
                extensions={"sni_hostname": host}) as response:
            check(self.permitted)
            status = response.status_code
            if 300 <= status < 400:
                # Follow same-host redirects only, re-validating the
                # target through the full public-URL/DNS pinning path.
                # Cross-host and private targets stay refused.
                location = response.headers.get("location", "")
                target = public_url(urljoin(url, location)) if location else None
                if (target is None or _redirects >= 3
                        or urlsplit(target).hostname != host):
                    raise ValueError("web_redirect_not_followed")
                # The redirect body is never read: reading it would
                # pull an unbounded response just to discard it.  The
                # stream context closes it unread.
                raise _SameHostRedirect(target)
            if status in (401, 403, 407, 429, 451):
                raise WebStopped("web_access_restricted")
            if absent_ok and status in (404, 410):
                return None
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if content_type.partition(";")[0].lower().strip() not in media:
                raise ValueError("web_media_refused")
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise ValueError("web_encoding_refused")
            buf = bytearray()
            async for block in response.aiter_raw(16384):
                check(self.permitted)
                buf.extend(block)
                if len(buf) > MAX_BYTES:
                    raise ValueError("web_document_limit")
            charset = re.search(r"charset\s*=\s*[\x22']?([a-zA-Z0-9_-]+)", content_type, re.I)
            encoding = (charset.group(1) if charset else "utf-8").lower()
            if encoding not in {"utf-8", "utf8", "iso-8859-1", "windows-1252", "shift_jis", "euc-jp"}:
                raise ValueError("web_charset_unsupported")
            return buf.decode(encoding, errors="replace")

    async def _robots_gate(self, url, *, max_pacing_wait=5, on_pacing=None):
        robots_url = "https://" + urlsplit(url).hostname + "/robots.txt"
        rules = await self.get(robots_url, {"text/plain"}, absent_ok=True)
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
    DROP = {"script", "style", "template", "iframe", "noscript", "nav", "footer",
            "form", "aside", "svg", "object", "embed"}
    SAFE = {"title", "main", "article", "section", "div", "span", "h1", "h2", "h3",
            "h4", "p", "a", "ul", "ol", "li", "pre", "blockquote", "table", "tr", "td",
            "th", "strong", "em", "b", "i", "br", "hr"}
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
                const root = document.querySelector('main, article, [role=main]') || document.body;
                for (const el of root.querySelectorAll(
                    'script,style,template,iframe,noscript,nav,footer,form,aside,svg,object,embed,[hidden],[aria-hidden=true]'
                )) el.remove();
                return [document.title.slice(0,250), root.innerText.slice(0,9200)];
            }""")
            return result
        except Exception as exc:
            if exc.__class__.__module__.startswith("playwright."):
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
    return type(error).__name__


async def discover(frontend, query, permitted, *, reader_factory=Reader,
                   browser_factory=Browser, on_failure=None):
    url = search_url(frontend, query)
    reader = reader_factory(permitted)
    try:
        async with browser_factory() as browser:
            check(permitted)
            html = await reader.document(url)
            check(permitted)
            links = await browser.read(html, searching="wiby" if public_url(frontend) == WIBY else True)
            # Distinct hosts, in search order.  A failed host does not
            # consume a result slot: fetching continues down the list
            # until enough pages are read or candidates run out, with
            # a small concurrency bound instead of strict serial waits.
            candidates = []
            seen_hosts = {urlsplit(url).hostname}
            for value in links[:12]:
                target = public_url(value)
                if not target:
                    continue
                host = urlsplit(target).hostname
                if host in seen_hosts:
                    continue
                seen_hosts.add(host)
                candidates.append(target)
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
                    except (httpx.HTTPError, ValueError, OSError) as error:
                        if on_failure is not None:
                            on_failure(urlsplit(target).hostname,
                                       failure_reason(error))
                        return None
                    check(permitted)
                    title = " ".join(title.split())[:250]
                    excerpt = " ".join(excerpt.split())[:4600]
                    if title and len(excerpt) >= 80:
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
                if len(results) >= 4:
                    break
            return results[:4]
    finally:
        await reader.http.aclose()
