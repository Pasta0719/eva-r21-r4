"""Operator-run, read-only smoke test. Uses a temporary browser/profile."""
import argparse
import asyncio
import sys
from urllib.parse import urlsplit

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# Load the exact release module without starting EVA or importing its GUI.
_spec = spec_from_file_location("eva_browser_probe", Path(__file__).parent / "eva" / "research" / "browser_web.py")
_web = module_from_spec(_spec)
_spec.loader.exec_module(_web)
Browser, Reader, discover = _web.Browser, _web.Reader, _web.discover

PUBLIC_FIXTURE = "https://www.iana.org/help/example-domains"
SEARCH = """<meta http-equiv="refresh" content="0;url=file:///refused">
<article class="result"><h3><a href="https://www.iana.org/help/example-domains">Example Domains</a></h3></article>
<article class="result"><h3><a href="https://127.0.0.1/private">Not allowed</a></h3></article>
<article class="result"><h3><a href="file:///refused">Not allowed</a></h3></article>"""
ARTICLE = ("<title>Browser fixture</title><main><p>This sample demonstrates that the browser actually reads "
           "the body of the public article and not just a search result title.</p>"
           "<script>document.body.innerText='UNSAFE_SCRIPT_EXECUTED'</script>"
           "<img src='https://127.0.0.1/private'><form>UNSAFE_FORM</form></main>")


async def run(args):
    async with asyncio.timeout(45):
        if args.frontend and not args.live:
            await check_search(args)
            return
        async with Browser() as browser:
            links = await browser.read(SEARCH, searching=True)
            if links != [PUBLIC_FIXTURE]:
                raise ValueError("browser_fixture_search_links")
            title, body = await browser.read(ARTICLE, searching=False)
            if title != "Browser fixture" or "actually reads" not in body or "UNSAFE_" in body:
                raise ValueError("browser_fixture_document_body")
            print("EVA_WEB_BROWSER_FIXTURE_OK", flush=True)
            if args.live:
                reader = Reader(lambda: True)
                async with reader.http:
                    markup = await reader.document(PUBLIC_FIXTURE)
                    title, body = await browser.read(markup, searching=False)
                if not title or not 80 <= len(body):
                    raise ValueError("web_live_body_missing")
                print(f"EVA_WEB_PUBLIC_PAGE_OK host={urlsplit(PUBLIC_FIXTURE).hostname} chars={len(body)}", flush=True)
        if args.frontend:
            await check_search(args)


async def check_search(args):
    rows = await discover(args.frontend, args.query, lambda: True)
    if not rows:
        raise ValueError("web_live_search_no_eligible_results")
    for url, _, excerpt in rows:
        print(f"EVA_WEB_SEARCH_PAGE_OK host={urlsplit(url).hostname} chars={len(excerpt)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="also read one real, fixed IANA public document")
    parser.add_argument("--frontend", help="https://wiby.me/ or authorized SearXNG HTTPS /search page")
    parser.add_argument("--query", help="public search words only")
    args = parser.parse_args()
    if bool(args.frontend) != bool(args.query):
        parser.error("--frontend and --query must be supplied together")
    try:
        asyncio.run(run(args))
    except Exception as exc:
        # No exception trace or private browser/profile paths.
        reason = str(exc)
        print("EVA_WEB_TEST_REFUSED " + (
            reason if (reason.startswith(("web_", "browser_fixture_")) and reason.isidentifier())
            else type(exc).__name__), file=sys.stderr)
        sys.exit(2)
